import pytest
from unittest.mock import patch, MagicMock
from backend import ai_utils

@patch('backend.ai_utils.genai')
def test_generate_caption(mock_genai):
    mock_model = MagicMock()
    mock_genai.GenerativeModel.return_value = mock_model
    mock_model.generate_content.return_value.text = "A test caption"
    
    # Mock Image.open to avoid actual file I/O errors with dummy bytes
    # Also mock environment variable for API key
    with patch('backend.ai_utils.Image.open') as mock_img, \
         patch.dict('os.environ', {'GOOGLE_GEMINI_API_KEY': 'test_key'}):
        result = ai_utils.generate_caption(b"dummy_image_bytes")
        assert result == "A test caption"

@patch('backend.ai_utils.OpenAI')
def test_get_metadata(mock_openai):
    mock_client = MagicMock()
    mock_openai.return_value = mock_client
    
    mock_response = MagicMock()
    mock_response.choices[0].message.content = '{"name": "Test Person", "type": "person"}'
    mock_client.chat.completions.create.return_value = mock_response
    
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test_key'}):
        result = ai_utils.get_metadata("caption", "user text", "extracted text")
        assert result["name"] == "Test Person"
        assert result["type"] == "person"

@patch('backend.ai_utils.requests.post')
def test_generate_audio(mock_post):
    mock_response = MagicMock()
    mock_response.content = b"audio_data"
    mock_response.raise_for_status.return_value = None
    mock_post.return_value = mock_response
    
    with patch.dict('os.environ', {'ELEVENLABS_API_KEY': 'test_key'}):
        result = ai_utils.generate_audio("Hello")
        assert result == b"audio_data"
