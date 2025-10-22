import io
import os
from typing import List, Tuple

import boto3
import streamlit as st
from PIL import Image

# ---------- AWS client helpers ----------
def get_rekognition_client():
    # Prefer Streamlit secrets, fallback to env
    aws_key = st.secrets.get("AWS_ACCESS_KEY_ID", os.getenv("AWS_ACCESS_KEY_ID"))
    aws_sec = st.secrets.get("AWS_SECRET_ACCESS_KEY", os.getenv("AWS_SECRET_ACCESS_KEY"))
    aws_region = st.secrets.get("AWS_REGION", os.getenv("AWS_REGION", "eu-central-1"))

    if not (aws_key and aws_sec):
        st.error("AWS credentials not found. Set Streamlit secrets or environment variables.")
        st.stop()

    return boto3.client(
        "rekognition",
        region_name=aws_region,
        aws_access_key_id=aws_key,
        aws_secret_access_key=aws_sec
    )

rekog = get_rekognition_client()

# ---------- UI ----------
st.set_page_config(page_title="Face ID + Age & Emotions", page_icon="🧠")
st.title("🧠 Face Identification + Age & Emotions (AWS Rekognition)")
st.caption("Upload training photos for a person (indexed into a Rekognition collection), "
           "then upload a test photo to predict identity, age, and emotions.")

with st.sidebar:
    st.header("⚙️ Settings")
    collection_id = st.text_input("Collection ID", value="photos-py")
    st.write("A Rekognition **collection** stores face descriptors you index from training photos.")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Create collection"):
            try:
                rekog.create_collection(CollectionId=collection_id)
                st.success(f"Collection '{collection_id}' created.")
            except rekog.exceptions.ResourceAlreadyExistsException:
                st.info(f"Collection '{collection_id}' already exists.")
            except Exception as e:
                st.error(str(e))

    with col2:
        if st.button("List collections"):
            try:
                cols = rekog.list_collections().get("CollectionIds", [])
                st.info(", ".join(cols) if cols else "No collections found.")
            except Exception as e:
                st.error(str(e))

    with col3:
        if st.button("Delete collection", type="secondary"):
            try:
                rekog.delete_collection(CollectionId=collection_id)
                st.warning(f"Collection '{collection_id}' deleted.")
            except rekog.exceptions.ResourceNotFoundException:
                st.info(f"Collection '{collection_id}' does not exist.")
            except Exception as e:
                st.error(str(e))

st.divider()

# ---------- Training section ----------
st.subheader("1) Train / Index faces")
person_name = st.text_input("Person name (ExternalImageId)", value="PersonA",
                            help="Used as ExternalImageId in Rekognition.")
train_imgs = st.file_uploader(
    "Upload multiple training photos (faces visible, good lighting).",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

if st.button("Index training faces", disabled=(not train_imgs)):
    indexed = 0
    errors = 0
    details = []
    for file in train_imgs:
        try:
            bytes_data = file.read()
            # Rekognition can take Bytes directly
            res = rekog.index_faces(
                CollectionId=collection_id,
                Image={"Bytes": bytes_data},
                ExternalImageId=person_name,
                DetectionAttributes=[],  # we only need features for matching here
                QualityFilter="AUTO"
            )
            n = len(res.get("FaceRecords", []))
            indexed += n
            details.append(f"{file.name}: {n} face(s) indexed")
        except Exception as e:
            errors += 1
            details.append(f"{file.name}: ERROR {e}")

    st.success(f"Indexed faces: {indexed}")
    if errors:
        st.warning(f"Files with errors: {errors}")
    with st.expander("Details"):
        st.write("\n".join(details))

st.caption("Tip: upload 3–10 varied photos (angles, glasses/no-glasses, different lighting).")

st.divider()

# ---------- Test / inference section ----------
st.subheader("2) Identify test photo + age & emotions")
conf_threshold = st.slider("Match threshold", 50, 99, 70, help="Minimum confidence for identity match.")
test_img = st.file_uploader("Upload test photo", type=["jpg", "jpeg", "png"])

def to_pil_and_bytes(upload) -> Tuple[Image.Image, bytes]:
    img = Image.open(upload).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return img, buf.getvalue()

def detect_age_emotions(img_bytes: bytes):
    resp = rekog.detect_faces(Image={"Bytes": img_bytes}, Attributes=["ALL"])
    faces = resp.get("FaceDetails", [])
    parsed = []
    for f in faces:
        age_low = f.get("AgeRange", {}).get("Low")
        age_high = f.get("AgeRange", {}).get("High")
        emotions = f.get("Emotions", [])
        # pick top emotion
        top_emo = None
        if emotions:
            top_emo = max(emotions, key=lambda e: e.get("Confidence", 0.0))
        parsed.append({
            "AgeLow": age_low,
            "AgeHigh": age_high,
            "AgeEstimate": round(((age_low or 0)+(age_high or 0))/2, 1) if (age_low and age_high) else None,
            "TopEmotion": top_emo.get("Type") if top_emo else None,
            "TopEmotionConfidence": round(top_emo.get("Confidence", 0.0), 2) if top_emo else None,
            "AllEmotions": emotions
        })
    return parsed

def search_identity(img_bytes: bytes, collection_id: str, threshold: float):
    try:
        resp = rekog.search_faces_by_image(
            CollectionId=collection_id,
            Image={"Bytes": img_bytes},
            FaceMatchThreshold=threshold,
            MaxFaces=5
        )
        matches = resp.get("FaceMatches", [])
        # Return best match (if any)
        if matches:
            best = max(matches, key=lambda m: m.get("Similarity", 0.0))
            face = best.get("Face", {})
            return {
                "Matched": True,
                "ExternalImageId": face.get("ExternalImageId"),
                "Similarity": round(best.get("Similarity", 0.0), 2),
                "FaceId": face.get("FaceId")
            }
        return {"Matched": False}
    except rekog.exceptions.ResourceNotFoundException:
        return {"Matched": False, "Error": f"Collection '{collection_id}' not found."}
    except Exception as e:
        return {"Matched": False, "Error": str(e)}

if test_img:
    pil, bytes_data = to_pil_and_bytes(test_img)
    st.image(pil, caption="Test photo", use_container_width=True)
    if st.button("Analyze"):
        with st.spinner("Analyzing with AWS Rekognition..."):
            # identity
            ident = search_identity(bytes_data, collection_id, float(conf_threshold))
            # age+emotions
            faces = detect_age_emotions(bytes_data)

        # -------- Results display --------
        st.markdown("#### Results")
        if "Error" in ident and ident["Error"]:
            st.error(ident["Error"])
        elif ident["Matched"]:
            who = ident["ExternalImageId"]
            sim = ident["Similarity"]
            verdict = "✅ **MATCH**" if who == person_name else "⚠️ **Different person**"
            st.write(f"{verdict} — Predicted: **{who}** (similarity: **{sim}%**). "
                     f"Expected: **{person_name}**.")
        else:
            st.warning("No face match above the threshold.")

        if not faces:
            st.info("No face was detected in the image.")
        else:
            # Show each detected face (usually 1)
            for i, f in enumerate(faces, 1):
                age_str = "Unknown"
                if f["AgeEstimate"] is not None:
                    age_str = f"~ {f['AgeEstimate']} (range {f['AgeLow']}-{f['AgeHigh']})"
                emo_str = "Unknown"
                if f["TopEmotion"]:
                    emo_str = f"{f['TopEmotion']} ({f['TopEmotionConfidence']}%)"

                st.write(f"**Face {i}:** Age {age_str} | Top emotion: **{emo_str}**")
                with st.expander(f"All emotions (Face {i})"):
                    st.json([{ "Type": e["Type"], "Confidence": round(e["Confidence"],2) } for e in f["AllEmotions"]])

st.divider()

# ---------- Diagnostics ----------
with st.expander("🔎 Collection contents (debug)"):
    if st.button("List faces in collection"):
        try:
            faces = []
            token = None
            while True:
                resp = rekog.list_faces(CollectionId=collection_id, NextToken=token) if token else \
                       rekog.list_faces(CollectionId=collection_id)
                faces.extend(resp.get("Faces", []))
                token = resp.get("NextToken")
                if not token:
                    break
            if not faces:
                st.info("No faces indexed yet.")
            else:
                st.write(f"Faces in '{collection_id}': {len(faces)}")
                st.table([{
                    "FaceId": f["FaceId"],
                    "ExternalImageId": f.get("ExternalImageId",""),
                    "Confidence": round(f.get("Confidence", 0.0), 2)
                } for f in faces])
        except Exception as e:
            st.error(str(e))
