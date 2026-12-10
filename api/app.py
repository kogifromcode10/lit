import os
import traceback
from pathlib import Path

import requests
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from api.agent import ask_agent, ask_agent_with_evaluation


API_URL = "https://api.ocr.space/parse/image"
OCR_API_KEY = os.getenv("OCR_SPACE_API_KEY")
SERVER_API_KEY = os.getenv("API_KEY")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 업로드 최대 10MB
CORS(app, allow_headers=["Content-Type", "X-API-Key", "data"])


def check_api_key():
    """새 X-API-Key 헤더와 기존 data 헤더를 모두 지원한다."""
    if not SERVER_API_KEY:
        app.logger.error("서버의 API_KEY 환경 변수가 설정되지 않았습니다.")
        return jsonify({
            "status": "error",
            "error": "서버 인증 설정이 완료되지 않았습니다.",
        }), 500

    client_key = request.headers.get("X-API-Key") or request.headers.get("data")
    if not client_key or client_key != SERVER_API_KEY:
        return jsonify({
            "status": "error",
            "error": "인증에 실패했습니다.",
        }), 401
    return None


def get_input_text():
    body = request.get_json(silent=True) or {}
    value = body.get("data", body.get("text", body.get("korean", "")))
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/get_reply", methods=["POST"])
def get_reply():
    auth_error = check_api_key()
    if auth_error:
        return auth_error

    question = get_input_text()
    if question is None:
        return jsonify({
            "status": "error",
            "error": "번역할 텍스트를 입력하세요.",
        }), 400

    try:
        answer = ask_agent(question)
        return jsonify({"status": "success", "result": answer}), 200
    except ValueError as error:
        return jsonify({"status": "error", "error": str(error)}), 400
    except Exception:
        app.logger.exception("번역 처리 실패")
        return jsonify({
            "status": "error",
            "error": "번역 처리 중 오류가 발생했습니다. 서버 로그를 확인해 주세요.",
        }), 500


    # 일반 번역 API와 동일하게 인증한다.
@app.route("/get_reply_with_evaluation", methods=["POST"])
def get_reply_with_evaluation():
    original = get_input_text()

    if original is None:
        return jsonify({
            "status": "error",
            "error": "번역할 작품을 입력해 주세요."
        }), 400

    try:
        result = ask_agent_with_evaluation(original)

        return jsonify({
            "status": "success",
            "reply": result["translation"],
            "evaluation": result["evaluation"]
        }), 200

    except Exception:
        app.logger.exception("번역 및 평가 처리 실패")

        return jsonify({
            "status": "error",
            "error": "번역 처리 중 오류가 발생했습니다."
        }), 500

def ocr_from_image_bytes(image_bytes: bytes, filename: str = "upload.jpg", language: str = "kor") -> str:
    if not OCR_API_KEY:
        raise RuntimeError("OCR_SPACE_API_KEY가 설정되지 않았습니다.")

    extension = Path(filename).suffix.lower().lstrip(".") or "jpg"
    allowed_extensions = {"jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"}
    if extension not in allowed_extensions:
        raise ValueError("지원하지 않는 이미지 형식입니다.")

    headers = {"apikey": OCR_API_KEY}
    payload = {
        "language": language,
        "isOverlayRequired": False,
        "OCREngine": 2,
    }
    mime_type = "image/png" if extension == "png" else "image/jpeg"
    files = {"file": (f"upload.{extension}", image_bytes, mime_type)}

    response = requests.post(
        API_URL,
        headers=headers,
        data=payload,
        files=files,
        timeout=(5, 60),
    )
    response.raise_for_status()
    result = response.json()

    if result.get("IsErroredOnProcessing"):
        message = result.get("ErrorMessage") or ["OCR 처리 오류"]
        raise RuntimeError(str(message))

    lines = []
    for parsed in result.get("ParsedResults", []):
        parsed_text = (parsed.get("ParsedText") or "").strip()
        if parsed_text:
            lines.append(parsed_text)
    return "\n".join(lines)


@app.route("/ocr_image", methods=["POST"])
def ocr_image():
    if "image" not in request.files:
        return jsonify({"error": "이미지 파일이 없습니다."}), 400

    uploaded_file = request.files["image"]
    image_bytes = uploaded_file.read()
    if not image_bytes:
        return jsonify({"error": "빈 이미지입니다."}), 400

    try:
        text = ocr_from_image_bytes(image_bytes, uploaded_file.filename or "upload.jpg")
        return jsonify({"text": text}), 200
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except requests.RequestException:
        app.logger.exception("OCR API 네트워크 오류")
        return jsonify({"error": "OCR API 네트워크 오류가 발생했습니다."}), 502
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 500
    except Exception:
        app.logger.exception("OCR 처리 실패")
        return jsonify({"error": "OCR 처리 중 알 수 없는 오류가 발생했습니다."}), 500


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "업로드 파일은 10MB 이하여야 합니다."}), 413


if __name__ == "__main__":
    # 로컬 개발과 컨테이너 배포 모두에서 접근할 수 있도록 0.0.0.0 사용
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=False)
