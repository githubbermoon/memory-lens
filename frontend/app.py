import gradio as gr
import requests
import os
import base64
import io
import tempfile
from PIL import Image

# Configuration
BACKEND_URL = os.environ.get("BACKEND_URL", "https://prakashpranjal001--memorylens-backend-fastapi-app.modal.run")

def decode_audio(b64_string):
    if not b64_string:
        return None
    return base64.b64decode(b64_string)

def capture_memory_ui(image, user_text):
    if image is None:
        return "Please upload an image.", None, None
    
    # Convert image to bytes
    img_byte_arr = io.BytesIO()
    Image.fromarray(image).save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()
    
    files = {
        "image": ("image.jpg", img_byte_arr, "image/jpeg")
    }
    
    # Construct query for the agent
    query = f"Remember this: {user_text}" if user_text else "Remember this image."
    data = {"query": query}
    
    try:
        response = requests.post(f"{BACKEND_URL}/chat", files=files, data=data)
        response.raise_for_status()
        result = response.json()
        
        text_resp = result.get("text_response", "Memory processed.")
        audio = decode_audio(result.get("audio_response"))
        
        # Extract metadata from reasoning steps if available
        metadata = {}
        reasoning_steps = result.get("reasoning_steps", [])
        for step in reasoning_steps:
            if step.get("action") == "SAVE_MEMORY" and step.get("success"):
                # The tool input params contain the metadata
                # We need to find the input params for this step. 
                # The executor result structure might vary, let's look at the 'result' or 'input'
                # Actually, the executor returns the *result* of the tool. 
                # To get the metadata, we might need to rely on the agent's text response or 
                # check if the tool output contains it.
                # For now, let's just show the tool result which is the memory ID.
                metadata = {"memory_id": step.get("result"), "status": "saved"}
                break
        
        audio_path = None
        if audio:
            temp_audio = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
            temp_audio.write(audio)
            temp_audio.close()
            audio_path = temp_audio.name
                
        return text_resp, audio_path, metadata
    except Exception as e:
        return f"Error: {e}", None, None

def identify_ui(image):
    if image is None:
        return "Please upload an image.", None
        
    img_byte_arr = io.BytesIO()
    Image.fromarray(image).save(img_byte_arr, format='JPEG')
    img_byte_arr = img_byte_arr.getvalue()
    
    files = {"image": ("image.jpg", img_byte_arr, "image/jpeg")}
    data = {"query": "Who or what is in this image?"}
    
    try:
        response = requests.post(f"{BACKEND_URL}/chat", files=files, data=data)
        response.raise_for_status()
        result = response.json()
        
        text_resp = result.get("text_response", "No match found.")
        audio = decode_audio(result.get("audio_response"))
        
        audio_path = None
        if audio:
            temp_audio = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
            temp_audio.write(audio)
            temp_audio.close()
            audio_path = temp_audio.name
                
        return text_resp, audio_path
    except Exception as e:
        return f"Error: {e}", None

def query_ui(text):
    if not text:
        return "Please enter a question.", None
        
    data = {"query": text}
    
    try:
        response = requests.post(f"{BACKEND_URL}/chat", data=data)
        response.raise_for_status()
        result = response.json()
        
        text_resp = result.get("text_response", "No answer found.")
        audio = decode_audio(result.get("audio_response"))
        
        audio_path = None
        if audio:
            temp_audio = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
            temp_audio.write(audio)
            temp_audio.close()
            audio_path = temp_audio.name
                
        return text_resp, audio_path
    except Exception as e:
        return f"Error: {e}", None

# Build UI
with gr.Blocks(title="MemoryLens") as demo:
    gr.Markdown("# 📸 MemoryLens Assistant")
    gr.Markdown("A memory assistant for the blind and low-vision.")
    
    with gr.Tab("Capture Memory"):
        with gr.Row():
            with gr.Column():
                c_image = gr.Image(label="Take a Photo")
                c_text = gr.Textbox(label="Description (Optional)", placeholder="Who is this? Where are we?")
                c_btn = gr.Button("Save Memory", variant="primary")
            with gr.Column():
                c_output_text = gr.Textbox(label="System Response")
                c_output_audio = gr.Audio(label="Audio Confirmation", autoplay=True)
                c_output_meta = gr.JSON(label="Saved Metadata")
        
        c_btn.click(capture_memory_ui, inputs=[c_image, c_text], outputs=[c_output_text, c_output_audio, c_output_meta])

    with gr.Tab("Who is this?"):
        with gr.Row():
            with gr.Column():
                i_image = gr.Image(label="Upload Photo")
                i_btn = gr.Button("Identify", variant="primary")
            with gr.Column():
                i_output_text = gr.Textbox(label="Answer")
                i_output_audio = gr.Audio(label="Audio Answer", autoplay=True)
        
        i_btn.click(identify_ui, inputs=[i_image], outputs=[i_output_text, i_output_audio])

    with gr.Tab("Ask about Past"):
        with gr.Row():
            with gr.Column():
                q_text = gr.Textbox(label="Question", placeholder="Where did I meet Suresh?")
                q_btn = gr.Button("Ask", variant="primary")
            with gr.Column():
                q_output_text = gr.Textbox(label="Answer")
                q_output_audio = gr.Audio(label="Audio Answer", autoplay=True)
        
        q_btn.click(query_ui, inputs=[q_text], outputs=[q_output_text, q_output_audio])

if __name__ == "__main__":
    demo.launch()

