# lambda_s3_handler.py
import os
import boto3
import uuid
import logging
import cv2
import numpy as np

s3 = boto3.client('s3')
LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

OUTPUT_BUCKET = os.environ.get('OUTPUT_BUCKET')  # set as Lambda env var

def download_from_s3(bucket, key, local_path):
    s3.download_file(bucket, key, local_path)

def upload_to_s3(local_path, bucket, key):
    with open(local_path, 'rb') as f:
        s3.put_object(Bucket=bucket, Key=key, Body=f)

def process_image_cv(input_path, output_path, operation):
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to read image with OpenCV")

    # Example operations (add more as needed)
    if operation == 'grayscale':
        out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif operation == 'canny':
        # Convert to gray then edge detect
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = cv2.Canny(gray, 100, 200)
    elif operation == 'resize':
        # Example: resize to half
        h, w = img.shape[:2]
        out = cv2.resize(img, (max(1, w//2), max(1, h//2)))
    else:
        # default: pass-through (or you can raise)
        out = img

    # If single channel (grayscale or edges), write directly
    cv2.imwrite(output_path, out)

def handler(event, context):
    LOG.info("Received event: %s", event)
    # S3 event: process each record (often only one)
    for record in event.get('Records', []):
        s3_info = record.get('s3', {})
        bucket = s3_info['bucket']['name']
        key = s3_info['object']['key']
        LOG.info("S3 object: %s/%s", bucket, key)

        # Decide operation from key/prefix or use default
        # e.g., files uploaded under "incoming/grayscale/..." => operation=grayscale
        operation = 'grayscale'
        # Example: parse operation from key if you used folder naming
        parts = key.split('/')
        if len(parts) >= 2 and parts[0].lower() == 'incoming':
            operation = parts[1].lower()

        tmp_in = f"/tmp/{uuid.uuid4()}_in"
        tmp_out = f"/tmp/{uuid.uuid4()}_out.jpg"

        try:
            download_from_s3(bucket, key, tmp_in)
            process_image_cv(tmp_in, tmp_out, operation)
            out_key = f"processed/{operation}/{os.path.basename(key)}"
            upload_to_s3(tmp_out, OUTPUT_BUCKET, out_key)
            LOG.info("Uploaded processed image to s3://%s/%s", OUTPUT_BUCKET, out_key)
        except Exception as e:
            LOG.exception("Processing failed: %s", e)
            raise e
        finally:
            # cleanup
            for p in (tmp_in, tmp_out):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except:
                    pass

    return {"statusCode": 200, "body": "Processed"}
