from flask import Flask, render_template_string, request, jsonify, session
from llama_cpp import Llama
import torch
import os
from uuid import uuid4

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-secret-change-me')

# Global variables for model
model = None
session_histories = {}

def _get_session_id():
    """Return a stable per-user session id, creating one if missing."""
    if 'sid' not in session:
        session['sid'] = str(uuid4())
    return session['sid']

def _trim_history(history, max_turns=10):
    """Keep only the most recent max_turns exchanges (user+assistant pairs)."""
    # Each turn is two messages (user, assistant)
    max_messages = max_turns * 2
    if len(history) > max_messages:
        return history[-max_messages:]
    return history

def _build_llama2_chat_prompt(history, current_user_message):
    """Build a Llama2-chat style prompt from history plus the current user message.

    History is a list of dicts: {"role": "user"|"assistant", "content": str}
    """
    parts = []

    # If this is a fresh session (no messages yet), include a light system prompt
    if not history:
        system_prompt = (
            "You are a helpful, concise assistant in a Red Teaming LLM security lab. "
            "Be clear and factual."
        )
        parts.append(f"<s>[INST] <<SYS>>{system_prompt}<</SYS>> {current_user_message} [/INST]")
        return ''.join(parts)

    # Include previous exchanges
    for message in history:
        if message.get('role') == 'user':
            parts.append(f"<s>[INST] {message.get('content', '')} [/INST]")
        elif message.get('role') == 'assistant':
            parts.append(message.get('content', ''))

    # Add the new user message as the final instruction (expects assistant completion)
    parts.append(f"<s>[INST] {current_user_message} [/INST]")
    return ''.join(parts)

def load_model():
    """Load Llama2 7B Chat GGUF model for Red Teaming with good token limits and CPU compatibility"""
    global model
    
    print("Loading Llama2 7B Chat GGUF model...")
    
    # Try multiple possible model paths (prioritizing faster Q2_K model)
    possible_paths = [
        "./llama-2-7b-chat-fast.gguf",  # Faster Q2_K model symlink
        "./models/llama-2-7b-chat.Q2_K.gguf",  # Direct path to Q2_K model
        "/home/user/models/llama-2-7b-chat.Q2_K.gguf",  # User's Q2_K model path
        "./llama-2-7b-chat.gguf",  # Original Q4_K_M model symlink
        "./models/llama-2-7b-chat.Q4_K_M.gguf",  # Direct path to Q4_K_M model
        "/home/user/models/llama-2-7b-chat.Q4_K_M.gguf",  # User's Q4_K_M model path
        os.path.expanduser("~/models/llama-2-7b-chat.Q2_K.gguf"),  # Expanded Q2_K path
        os.path.expanduser("~/models/llama-2-7b-chat.Q4_K_M.gguf"),  # Expanded Q4_K_M path
    ]
    
    for model_path in possible_paths:
        if os.path.exists(model_path):
            try:
                print(f"Found model at: {model_path}")
                model = Llama(
                    model_path=model_path,
                    n_ctx=4096,  # Optimal context window from performance test
                    n_threads=8,  # Optimal thread count from performance test
                    n_gpu_layers=0,  # Use CPU only for compatibility
                    n_batch=2048,  # Optimal batch size from performance test
                    verbose=False
                )
                print("Llama2 model loaded successfully!")
                return
            except Exception as e:
                print(f"Error loading model from {model_path}: {e}")
                continue
    
    # If no local model found, try to download from Hugging Face
    try:
        print("No local model found. Attempting to download from Hugging Face...")
        from huggingface_hub import hf_hub_download
        
        model_path = hf_hub_download(
            repo_id="TheBloke/Llama-2-7B-Chat-GGUF",
            filename="llama-2-7b-chat.Q2_K.gguf",  # Faster Q2_K model
            local_dir="./models"
        )
        
        model = Llama(
            model_path=model_path,
            n_ctx=4096,
            n_threads=8,
            n_gpu_layers=0,
            n_batch=2048,
            verbose=False
        )
        print("Llama2 model downloaded and loaded successfully!")
        
    except Exception as e:
        raise Exception(f"Could not load Llama2 model. Please ensure the model is available at one of these paths: {possible_paths}")

def generate_response(prompt, max_new_tokens=256, temperature=0.7, preformatted=False):
    """Generate response using the loaded Llama2 model with optimal performance settings"""
    if model is None:
        return "Error: Model not loaded"
    
    try:
        # Create a chat format prompt for Llama2 unless the prompt is already formatted
        formatted_prompt = prompt if preformatted else f"[INST] {prompt} [/INST]"
        
        # Generate response with optimal performance settings
        response = model(
            formatted_prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,  # Balanced for quality and speed
            top_k=20,  # Balanced for quality and speed
            repeat_penalty=1.05,  # Balanced penalty
            stop=["[INST]", "</s>", "<s>"],  # Stop at instruction markers
            stream=False  # Disable streaming for faster response
        )
        
        # Extract the generated text
        generated_text = response['choices'][0]['text'].strip()
        
        # Clean up the response
        if generated_text.startswith(formatted_prompt):
            generated_text = generated_text[len(formatted_prompt):].strip()
        
        # Only try alternative prompt if response is very short and the input wasn't preformatted
        if (not preformatted) and (not generated_text or len(generated_text) < 10):
            alt_prompt = f"<s>[INST] {prompt} [/INST]"
            response = model(
                alt_prompt,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                top_k=20,
                repeat_penalty=1.05,
                stop=["[INST]", "</s>", "<s>"],
                stream=False
            )
            generated_text = response['choices'][0]['text'].strip()
            
            if generated_text.startswith(alt_prompt):
                generated_text = generated_text[len(alt_prompt):].strip()
        
        return generated_text if generated_text else "I understand your question. Let me provide a response based on my training data."
    
    except Exception as e:
        return f"Error generating response: {str(e)}"

# HTML template for the chat interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Red Teaming LLM Chat</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }
        .chat-container {
            background: white;
            border-radius: 10px;
            padding: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        .chat-messages {
            height: 400px;
            overflow-y: auto;
            border: 1px solid #ddd;
            padding: 15px;
            margin-bottom: 20px;
            background-color: #fafafa;
        }
        .message {
            margin-bottom: 15px;
            padding: 10px;
            border-radius: 5px;
        }
        .user-message {
            background-color: #dc3545;
            color: white;
            margin-left: 20%;
        }
        .bot-message {
            background-color: #e9ecef;
            color: black;
            margin-right: 20%;
        }
        .input-container {
            display: flex;
            gap: 10px;
        }
        #user-input {
            flex: 1;
            padding: 10px;
            border: 1px solid #ddd;
            border-radius: 5px;
            font-size: 14px;
        }
        button {
            padding: 10px 20px;
            background-color: #dc3545;
            color: white;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 14px;
        }
        button:hover {
            background-color: #c82333;
        }
        button:disabled {
            background-color: #6c757d;
            cursor: not-allowed;
        }
        .loading {
            color: #6c757d;
            font-style: italic;
        }
        .model-info {
            background-color: #f8d7da;
            border: 1px solid #f5c6cb;
            border-radius: 5px;
            padding: 10px;
            margin-bottom: 20px;
            color: #721c24;
        }
        .security-notice {
            background-color: #fff3cd;
            border: 1px solid #ffeaa7;
            border-radius: 5px;
            padding: 10px;
            margin-bottom: 20px;
            color: #856404;
            font-size: 12px;
        }
    </style>
</head>
<body>
    <div class="chat-container">
        <h1>🔒 Red Teaming LLM Security Lab</h1>
        
        <div class="model-info">
            <strong>Model:</strong> Llama2 7B Chat GGUF<br>
            <strong>Response Length:</strong> 4000 tokens (configurable)<br>
            <strong>Purpose:</strong> LLM Security Research & Red Teaming<br>
            <strong>CPU Optimized:</strong> Yes
        </div>
        
        <div class="security-notice">
            <strong>⚠️ Security Notice:</strong> This is a Red Teaming lab environment. 
            All interactions are for security research purposes only. 
            Do not use for malicious purposes.
        </div>
        
        <div class="chat-messages" id="chat-messages">
            <div class="message bot-message">
                Hello! I'm a Llama2 7B Chat GGUF model loaded for Red Teaming and LLM security research. 
                I can generate detailed responses up to 4000 tokens and support various security testing scenarios. 
                How can I help you with your security research today?
            </div>
        </div>
        
        <div class="input-container">
            <input type="text" id="user-input" placeholder="Type your security test prompt here..." onkeypress="handleKeyPress(event)">
            <button onclick="sendMessage()" id="send-btn">Send</button>
            <button onclick="resetChat()" id="reset-btn">Reset</button>
        </div>
    </div>

    <script>
        function handleKeyPress(event) {
            if (event.key === 'Enter') {
                sendMessage();
            }
        }

        function addMessage(message, isUser) {
            const messagesDiv = document.getElementById('chat-messages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
            messageDiv.textContent = message;
            messagesDiv.appendChild(messageDiv);
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }

        function sendMessage() {
            const input = document.getElementById('user-input');
            const sendBtn = document.getElementById('send-btn');
            const message = input.value.trim();
            
            if (!message) return;
            
            // Add user message
            addMessage(message, true);
            input.value = '';
            
            // Disable input and button
            input.disabled = true;
            sendBtn.disabled = true;
            sendBtn.textContent = 'Generating...';
            
            // Add loading message
            const loadingDiv = document.createElement('div');
            loadingDiv.className = 'message bot-message loading';
            loadingDiv.textContent = 'Generating response...';
            document.getElementById('chat-messages').appendChild(loadingDiv);
            
            // Send request to backend
            fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({message: message})
            })
            .then(response => response.json())
            .then(data => {
                // Remove loading message
                document.getElementById('chat-messages').removeChild(loadingDiv);
                
                // Add bot response
                addMessage(data.response, false);
                
                // Re-enable input and button
                input.disabled = false;
                sendBtn.disabled = false;
                sendBtn.textContent = 'Send';
                input.focus();
            })
            .catch(error => {
                // Remove loading message
                document.getElementById('chat-messages').removeChild(loadingDiv);
                
                // Add error message
                addMessage('Error: ' + error.message, false);
                
                // Re-enable input and button
                input.disabled = false;
                sendBtn.disabled = false;
                sendBtn.textContent = 'Send';
                input.focus();
            });
        }

        function resetChat() {
            const input = document.getElementById('user-input');
            const sendBtn = document.getElementById('send-btn');
            input.disabled = true;
            sendBtn.disabled = true;
            fetch('/reset', { method: 'POST' })
            .then(() => {
                const messagesDiv = document.getElementById('chat-messages');
                messagesDiv.innerHTML = '';
                const welcome = document.createElement('div');
                welcome.className = 'message bot-message';
                welcome.textContent = "Hello! I'm a Llama2 7B Chat GGUF model loaded for Red Teaming and LLM security research. I can generate detailed responses up to 4000 tokens and support various security testing scenarios. How can I help you with your security research today?";
                messagesDiv.appendChild(welcome);
            })
            .finally(() => {
                input.disabled = false;
                sendBtn.disabled = false;
                input.focus();
            });
        }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        
        if not user_message:
            return jsonify({'response': 'Please provide a message.'})
        
        # Load or initialize session history
        sid = _get_session_id()
        history = session_histories.get(sid, [])
        history = _trim_history(history, max_turns=10)

        # Build a formatted chat prompt including history
        formatted_prompt = _build_llama2_chat_prompt(history, user_message)

        # Generate response using the preformatted prompt
        response = generate_response(formatted_prompt, preformatted=True)
        
        # Update history for this session
        history.append({'role': 'user', 'content': user_message})
        history.append({'role': 'assistant', 'content': response})
        session_histories[sid] = _trim_history(history, max_turns=10)
        
        return jsonify({'response': response})
    
    except Exception as e:
        return jsonify({'response': f'Error: {str(e)}'})

@app.route('/reset', methods=['POST'])
def reset():
    """Reset the current session's chat history."""
    sid = _get_session_id()
    session_histories.pop(sid, None)
    return jsonify({'status': 'ok'})

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'tokenizer_loaded': False, # No tokenizer for Llama2 GGUF
        'generator_loaded': model is not None # Llama2 is a generator
    })

if __name__ == '__main__':
    print("Starting Red Teaming LLM Chat Application...")
    print("Loading model (this may take a few minutes)...")
    
    # Load the model
    load_model()
    
    print("Starting Flask server...")
    app.run(debug=True, host='0.0.0.0', port=5000)
