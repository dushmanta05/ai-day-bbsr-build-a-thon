import streamlit as st
import requests
from dotenv import load_dotenv
import json
from typing import Optional
import uuid
import os

load_dotenv()

st.set_page_config(
    page_title="Oddoc: RAG Document Q&A in Odia", page_icon="📚", layout="wide"
)

DEFAULT_API_BASE_URL = os.getenv("BACKEND_API_URL", "http://127.0.0.1:8005")
DOCUMENT_UPLOAD_URL = f"{DEFAULT_API_BASE_URL}/document/upload"
CHAT_URL = f"{DEFAULT_API_BASE_URL}/chat/"
LLM_VALIDATE_KEY_URL = f"{DEFAULT_API_BASE_URL}/llm/validate-key"
LLM_TEST_URL = f"{DEFAULT_API_BASE_URL}/llm/test"
LLM_HEALTH_URL = f"{DEFAULT_API_BASE_URL}/llm/health"


def is_backend_alive():
    """Check if backend API is accessible"""
    try:
        response = requests.get(f"{DEFAULT_API_BASE_URL}/", timeout=5)
        return response.status_code == 200
    except:
        return False


def validate_llm_key():
    """Validate LLM API key"""
    try:
        response = requests.post(LLM_VALIDATE_KEY_URL, timeout=10)
        return response.status_code == 200, response.json()
    except:
        return False, {"error": "Could not connect to backend"}


def test_llm_connection():
    """Test LLM connection"""
    try:
        response = requests.post(LLM_TEST_URL, timeout=15)
        return response.status_code == 200, response.json()
    except:
        return False, {"error": "Could not connect to backend"}


def check_llm_health():
    """Check LLM health"""
    try:
        response = requests.get(LLM_HEALTH_URL, timeout=10)
        return response.status_code == 200, response.json()
    except:
        return False, {"error": "Could not connect to backend"}


def upload_document(file):
    """Upload document to backend"""
    try:
        files = {"file": file}
        response = requests.post(DOCUMENT_UPLOAD_URL, files=files, timeout=30)
        return response.status_code == 200, response.json()
    except Exception as e:
        return False, {"error": str(e)}


def chat_with_document(
    message: str,
    chat_id: Optional[str] = None,
    stream: bool = True,
    output_language: str = "odia",
):
    """Send message to backend chat endpoint"""
    try:
        user_id = getattr(st.session_state, "current_user_id", str(uuid.uuid4()))

        payload = {
            "message": message,
            "chat_id": chat_id,
            "user_id": user_id,
            "stream": stream,
            "max_context_chunks": 8,
            "similarity_threshold": 0.4,
            "output_language": output_language,
        }

        if stream:
            response = requests.post(CHAT_URL, json=payload, stream=True, timeout=30)

            if response.status_code != 200:
                if response.status_code == 500:
                    try:
                        error_data = response.json()
                        if "detail" in error_data:
                            yield False, {"response": error_data["detail"]}, ""
                        else:
                            yield False, {
                                "error": f"Server error: {response.status_code}"
                            }, ""
                    except:
                        yield False, {
                            "response": "Sorry, I couldn't process your request. Please try again."
                        }, ""
                else:
                    yield False, {
                        "error": f"Chat request failed with status {response.status_code}: {response.text}"
                    }, ""
                return

            full_response = ""
            for line in response.iter_lines():
                if line:
                    try:
                        line_json = json.loads(line.decode("utf-8"))
                        if isinstance(line_json, dict):
                            if "text" in line_json:
                                full_response = line_json["text"]
                                yield True, line_json, full_response
                            elif "response" in line_json:
                                full_response = line_json["response"]
                                yield True, line_json, full_response
                            elif "finished" in line_json and line_json["finished"]:
                                yield True, line_json, full_response
                    except json.JSONDecodeError:
                        continue

            yield True, {
                "chat_id": chat_id or str(uuid.uuid4()),
                "finished": True,
            }, full_response
        else:
            response = requests.post(CHAT_URL, json=payload, timeout=30)
            if response.status_code == 200:
                data = response.json()
                yield True, data, data.get("response", "")
            else:
                if response.status_code == 500:
                    try:
                        error_data = response.json()
                        if "detail" in error_data:
                            yield False, {"response": error_data["detail"]}, ""
                        else:
                            yield False, {
                                "response": "Sorry, I couldn't process your request. Please try again."
                            }, ""
                    except:
                        yield False, {
                            "response": "Sorry, I couldn't process your request. Please try again."
                        }, ""
                else:
                    yield False, {
                        "error": f"Chat request failed with status {response.status_code}: {response.text}"
                    }, ""

    except Exception as e:
        yield False, {"error": str(e)}, ""


def main():
    st.title("📚 Oddoc: Talk with your Odia docs")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "current_chat_id" not in st.session_state:
        st.session_state.current_chat_id = None
    if "documents_uploaded" not in st.session_state:
        st.session_state.documents_uploaded = []
    if "current_user_id" not in st.session_state:
        st.session_state.current_user_id = str(uuid.uuid4())
    if "selected_language" not in st.session_state:
        st.session_state.selected_language = "odia"

    with st.sidebar:
        st.header("⚙️ Settings")

        api_base_url = st.text_input("API Base URL", value=DEFAULT_API_BASE_URL)
        if api_base_url != DEFAULT_API_BASE_URL:
            st.session_state.api_base_url = api_base_url
            st.success(f"API URL updated to: {api_base_url}")

        with st.expander("Backend Status", expanded=True):
            backend_alive = is_backend_alive()
            if backend_alive:
                st.success("✅ Backend is running")
            else:
                st.error("🔴 Backend is not accessible")
                st.info(
                    "Please make sure your backend server is running on the specified URL"
                )

        if st.button("Validate LLM API Key & Connection"):
            with st.spinner("Validating..."):
                is_valid, validation_result = validate_llm_key()
                if is_valid:
                    st.success("✅ API key is valid")
                    if validation_result.get("model_available"):
                        st.success(
                            f"✅ Model {validation_result.get('current_model', 'default')} is available"
                        )
                    else:
                        st.warning("⚠️ Current model might not be available")
                else:
                    st.error(
                        f"🔴 API key validation failed: {validation_result.get('error', 'Unknown error')}"
                    )

            is_ready, test_result = test_llm_connection()
            if is_ready:
                st.success("✅ LLM connection is working")
            else:
                st.error(
                    f"🔴 LLM connection test failed: {test_result.get('error', 'Unknown error')}"
                )

            health_ok, health_result = check_llm_health()
            if health_ok:
                if health_result.get("status") == "healthy":
                    st.success("✅ LLM service is healthy")
                else:
                    st.warning(
                        f"⚠️ LLM service status: {health_result.get('status', 'unknown')}"
                    )
            else:
                st.error(
                    f"🔴 LLM health check failed: {health_result.get('error', 'Unknown error')}"
                )

        st.divider()

        if st.button("🔄 Start New Chat"):
            st.session_state.chat_history = []
            st.session_state.current_chat_id = None
            st.rerun()

        st.divider()

        st.header("📤 Upload Documents")

        uploaded_files = st.file_uploader(
            "Choose documents to upload",
            type=["pdf", "txt", "docx", "doc", "md", "markdown"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for uploaded_file in uploaded_files:
                if st.button(
                    f"Upload {uploaded_file.name}", key=f"upload_{uploaded_file.name}"
                ):
                    with st.spinner(f"Uploading {uploaded_file.name}..."):
                        success, response = upload_document(uploaded_file)
                        if success:
                            st.session_state.documents_uploaded.append(
                                {
                                    "name": uploaded_file.name,
                                    "status": response.get("status", "uploaded"),
                                    "message": response.get(
                                        "message", "Upload successful"
                                    ),
                                    "document_id": response.get("document_id"),
                                }
                            )
                            st.success(
                                f"✅ {uploaded_file.name} uploaded successfully!"
                            )
                        else:
                            st.error(
                                f"🔴 Failed to upload {uploaded_file.name}: {response.get('detail', response.get('error', 'Unknown error'))}"
                            )

        if st.session_state.documents_uploaded:
            st.divider()
            st.subheader("📋 Uploaded Documents")
            for i, doc in enumerate(st.session_state.documents_uploaded):
                status_icon = "✅" if doc.get("status") != "PENDING" else "⏳"
                st.write(f"{status_icon} {doc['name']}")
                if doc.get("message"):
                    st.caption(f"Status: {doc['message']}")

    st.header("💬 Chat with Your Documents")

    col1, col2 = st.columns([3, 1])
    with col2:
        language_options = {"odia": "ଓଡ଼ିଆ (Odia)", "english": "English"}
        selected_language = st.selectbox(
            "Response Language:",
            options=list(language_options.keys()),
            format_func=lambda x: language_options[x],
            index=0,
            key="language_selector",
        )
        st.session_state.selected_language = selected_language

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat input
    user_input = st.chat_input("Ask a question about your documents...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            for success, response_data, response_text in chat_with_document(
                user_input,
                st.session_state.current_chat_id,
                stream=True,
                output_language=st.session_state.selected_language,
            ):
                if success:
                    if response_text:
                        full_response = response_text
                        message_placeholder.markdown(full_response + "▌")

                    if (
                        "chat_id" in response_data
                        and st.session_state.current_chat_id is None
                    ):
                        st.session_state.current_chat_id = response_data["chat_id"]

                    if response_data.get("finished", False):
                        message_placeholder.markdown(full_response)
                        break
                else:
                    error_detail = response_data.get("error", "Unknown error")

                    if (
                        isinstance(error_detail, str)
                        and "status 500" in error_detail
                        and "detail" in error_detail
                    ):
                        try:
                            import re

                            detail_match = re.search(
                                r'"detail":\s*"([^"]+)"', error_detail
                            )
                            if detail_match:
                                full_response = detail_match.group(1)
                            else:
                                full_response = "Sorry, I couldn't process your request. Please try again."
                        except:
                            full_response = "Sorry, I couldn't process your request. Please try again."
                    else:
                        if isinstance(
                            response_data.get("response", ""), str
                        ) and "couldn't process your request" in response_data.get(
                            "response", ""
                        ):
                            full_response = response_data["response"]
                        else:
                            full_response = "Sorry, I couldn't process your request. Please try again."

                    message_placeholder.markdown(full_response)
                    break

        if full_response.strip():
            st.session_state.chat_history.append(
                {"role": "assistant", "content": full_response}
            )
        else:
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": "Sorry, I couldn't generate a response. Please try again.",
                }
            )


if __name__ == "__main__":
    main()
