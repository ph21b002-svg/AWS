# lambda_api_handler.py
import os
import boto3
import cv2
import numpy as np
import base64
import tempfile
import requests
import json
import logging
import uuid

s3 = boto3.client('s3')
LOG = logging.getLogger()
LOG.setLevel(logging.INFO)

OUTPUT_BUCKET = os.environ.get('OUTPUT_BUCKET')  # set in Lambda env

def upload_to_s3_bytes(data_bytes, bucket, key, content_type='image/jpeg'):
    s3.put_object(Bucket=bucket, Key=key, Body=data_bytes, ContentType=content_type)
    return f"https://{bucket}.s3.amazonaws.com/{key}"

def decode_base64_to_file(b64string, local_path):
    data = base64.b64decode(b64string)
    with open(local_path, 'wb') as f:
        f.write(data)

def download_url_to_file(url, local_path):
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    with open(local_path, 'wb') as f:
        f.write(resp.content)

def process_image_cv(input_path, output_path, operation):
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Failed to read image with OpenCV")

    if operation == 'grayscale':
        out = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif operation == 'canny':
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        out = cv2.Canny(gray, 100, 200)
    elif operation == 'rotate':
        (h, w) = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), 90, 1.0)
        out = cv2.warpAffine(img, M, (w, h))
    else:
        out = img

    cv2.imwrite(output_path, out)

def handler(event, context):
    LOG.info("Event: %s", event)
    # If using Lambda Proxy integration, body may be JSON string
    body = event.get('body')
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except:
            body = {}

    operation = body.get('operation', 'grayscale')
    image_b64 = body.get('image_base64')
    image_url = body.get('url')
    filename = f"{uuid.uuid4()}.jpg"

    tmp_in = f"/tmp/{uuid.uuid4()}_in.jpg"
    tmp_out = f"/tmp/{uuid.uuid4()}_out.jpg"

    try:
        if image_b64:
            decode_base64_to_file(image_b64, tmp_in)
        elif image_url:
            download_url_to_file(image_url, tmp_in)
        else:
            return {"statusCode": 400, "body": json.dumps({"message": "No image provided"})}

        process_image_cv(tmp_in, tmp_out, operation)

        out_key = f"api_processed/{operation}/{filename}"
        with open(tmp_out, 'rb') as f:
            data = f.read()
        url = upload_to_s3_bytes(data, OUTPUT_BUCKET, out_key)
        return {
            "statusCode": 200,
            "body": json.dumps({"message": "success", "processed_image_url": url})
        }
    except Exception as e:
        LOG.exception("API processing failed")
        return {"statusCode": 500, "body": json.dumps({"message": "error", "error": str(e)})}
    finally:
        for p in (tmp_in, tmp_out):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except:
                pass
