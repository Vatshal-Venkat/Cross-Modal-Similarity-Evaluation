#MAYnew
!pip install gradio transformers sentence-transformers torchaudio open-clip-torch datasets torchvision --quiet
!pip uninstall -y gcsfs fsspec
!pip install gradio transformers==4.41.2 sentence-transformers torchaudio open-clip-torch datasets==2.19.0 torchvision==0.17.1 fsspec==2025.3.2 --quiet
import gradio as gr
import numpy as np
import torch
import cv2
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import euclidean, cityblock
from scipy.stats import pearsonr
from datasets import load_dataset
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms
from torchaudio.datasets import SPEECHCOMMANDS

from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import Wav2Vec2Processor, Wav2Vec2Model
import torchaudio
import open_clip
import matplotlib.pyplot as plt
import io

# ---------------- Model Setup ----------------
text_model_cache = {}
cross_encoder_cache = {}

# Enhanced Sentence Transformer Embeddings + Optional Cross-Encoder
def get_text_embedding(text, model_name):
    if model_name not in text_model_cache:
        text_model_cache[model_name] = SentenceTransformer(model_name)
    model = text_model_cache[model_name]

    encoded_input = model.tokenizer(text, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        model_output = model._first_module().auto_model(**encoded_input)

    attention_mask = encoded_input['attention_mask']
    token_embeddings = model_output.last_hidden_state

    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    sum_mask = input_mask_expanded.sum(dim=1)
    mean_pooled = sum_embeddings / sum_mask

    embedding = mean_pooled.squeeze().numpy()
    return embedding / np.linalg.norm(embedding + 1e-10)

def get_cross_encoder_score(text1, text2, model_name="cross-encoder/stsb-roberta-base"):
    if model_name not in cross_encoder_cache:
        cross_encoder_cache[model_name] = CrossEncoder(model_name)
    model = cross_encoder_cache[model_name]
    score = model.predict([(text1, text2)])
    return float(score[0])

# OpenCLIP for image and video
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
clip_model.eval()

def get_image_embedding(image_path, model_name):
    image = Image.open(image_path).convert("RGB")
    image_tensor = clip_preprocess(image).unsqueeze(0)
    with torch.no_grad():
        emb = clip_model.encode_image(image_tensor).squeeze().numpy()
    return emb / np.linalg.norm(emb + 1e-10)

# Audio with Wav2Vec2
audio_processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
audio_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h")
audio_model.eval()

def get_audio_embedding(audio_path, model_name):
    waveform, sr = torchaudio.load(audio_path)
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(waveform)
    inputs = audio_processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = audio_model(**inputs)
    emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return emb / np.linalg.norm(emb + 1e-10)

# Video embeddings using sampled frames + OpenCLIP
def get_video_embedding(video_path, model_name, num_frames=5):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    selected_frames = np.linspace(0, frame_count - 1, num_frames).astype(int)

    embeddings = []
    for frame_num in selected_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image_tensor = clip_preprocess(image).unsqueeze(0)
        with torch.no_grad():
            emb = clip_model.encode_image(image_tensor).squeeze().numpy()
        embeddings.append(emb)

    cap.release()
    if embeddings:
        emb = np.mean(embeddings, axis=0)
        return emb / np.linalg.norm(emb + 1e-10)
    else:
        return np.zeros(512)

# ---------------- Accuracy Validation Functions ----------------
def validate_text_models():
    try:
        sts_dataset = load_dataset("glue", "stsb", split="validation")
        results = {}

        for model_name in ["all-MiniLM-L6-v2", "paraphrase-MiniLM-L3-v2"]:
            model = SentenceTransformer(model_name)
            predictions = []
            labels = []

            for example in sts_dataset:
                emb1 = model.encode(example['sentence1'])
                emb2 = model.encode(example['sentence2'])
                sim = cosine_similarity([emb1], [emb2])[0][0]
                predictions.append(sim)
                labels.append(example['label']/5.0)

            correlation = pearsonr(predictions, labels)[0]
            results[model_name] = round(float(correlation), 3)

        return {"Text Model Validation": results}
    except Exception as e:
        print(f"Text validation error: {str(e)}")
        return {"Text Model Validation": "Error during validation"}

def validate_image_model():
    try:
        transform = clip_preprocess
        dataset = CIFAR10(root='./data', train=False, download=True, transform=transform)

        class_embeddings = {}
        for class_idx in range(10):
            class_samples = [img for img, label in dataset if label == class_idx][:100]
            with torch.no_grad():
                embeddings = clip_model.encode_image(torch.stack(class_samples))
            class_embeddings[class_idx] = embeddings.mean(dim=0)

        intra_sim = []
        inter_sim = []
        for i in range(10):
            for j in range(10):
                sim = cosine_similarity([class_embeddings[i]], [class_embeddings[j]])[0][0]
                if i == j:
                    intra_sim.append(sim)
                else:
                    inter_sim.append(sim)

        return {
            "Image Model Validation": {
                "CLIP": {
                    "Intra-class similarity": round(float(np.mean(intra_sim)), 3),
                    "Inter-class similarity": round(float(np.mean(inter_sim)), 3),
                    "Separation": round(float(np.mean(intra_sim) - np.mean(inter_sim)), 3)
                }
            }
        }
    except Exception as e:
        print(f"Image validation error: {str(e)}")
        return {"Image Model Validation": "Error during validation"}

def validate_audio_model():
    try:
        dataset = SPEECHCOMMANDS(root='./data', download=True)
        word_embeddings = {}

        for waveform, sample_rate, label, *_ in dataset:
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(sample_rate, 16000)(waveform)
            inputs = audio_processor(waveform, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.no_grad():
                outputs = audio_model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

            if label not in word_embeddings:
                word_embeddings[label] = []
            word_embeddings[label].append(emb)

        mean_embeddings = {k: np.mean(v, axis=0) for k, v in word_embeddings.items()}
        words = list(mean_embeddings.keys())[:10]  # Limit to 10 words for speed

        same_word_sim = []
        diff_word_sim = []

        for i, word1 in enumerate(words):
            for word2 in words[i:]:
                sim = cosine_similarity([mean_embeddings[word1]], [mean_embeddings[word2]])[0][0]
                if word1 == word2:
                    same_word_sim.append(sim)
                else:
                    diff_word_sim.append(sim)

        return {
            "Audio Model Validation": {
                "WAV2VEC": {
                    "Same-word similarity": round(float(np.mean(same_word_sim)), 3),
                    "Different-word similarity": round(float(np.mean(diff_word_sim)), 3),
                    "Separation": round(float(np.mean(same_word_sim) - np.mean(diff_word_sim)), 3)
                }
            }
        }
    except Exception as e:
        print(f"Audio validation error: {str(e)}")
        return {"Audio Model Validation": "Error during validation"}

# ---------------- Similarity Evaluation Logic ----------------
def evaluate_similarities(text1, text2, img1, img2, audio1, audio2, video1, video2,
                          text_models, img_models, audio_models, video_models):

    results = {}

    # TEXT
    if text1 and text2 and text_models:
        text_results = {}
        for model in text_models:
            emb1 = get_text_embedding(text1, model)
            emb2 = get_text_embedding(text2, model)
            sim = cosine_similarity([emb1], [emb2])[0][0]
            text_results[model] = round(float(sim), 3)

        # Add cross-encoder score
        cross_score = get_cross_encoder_score(text1, text2)
        text_results["cross-encoder/stsb-roberta-base"] = round(cross_score, 3)
        results["Text"] = text_results

    # IMAGE
    if img1 and img2 and img_models:
        img_results = {}
        for model in img_models:
            emb1 = get_image_embedding(img1, model)
            emb2 = get_image_embedding(img2, model)
            cos_sim = cosine_similarity([emb1], [emb2])[0][0]
            euc_dist = euclidean(emb1, emb2)
            man_dist = cityblock(emb1, emb2)
            img_results[model] = {
                "Cosine": round(float(cos_sim), 3),
                "Euclidean": round(float(euc_dist), 3),
                "Manhattan": round(float(man_dist), 3)
            }
        results["Image"] = img_results

    # AUDIO
    if audio1 and audio2 and audio_models:
        audio_results = {}
        for model in audio_models:
            emb1 = get_audio_embedding(audio1, model)
            emb2 = get_audio_embedding(audio2, model)
            sim = cosine_similarity([emb1], [emb2])[0][0]
            audio_results[model] = round(float(sim), 3)
        results["Audio"] = audio_results

    # VIDEO
    if video1 and video2 and video_models:
        video_results = {}
        for model in video_models:
            emb1 = get_video_embedding(video1, model)
            emb2 = get_video_embedding(video2, model)
            sim = cosine_similarity([emb1], [emb2])[0][0]
            video_results[model] = round(float(sim), 3)
        results["Video"] = video_results

    return results

def render_similarity_graphs(similarity_data):
    figs = []

    for modality, model_data in similarity_data.items():
        labels = []
        cosine_vals = []
        euclidean_vals = []
        manhattan_vals = []

        for model, scores in model_data.items():
            labels.append(model)

            if isinstance(scores, float):
                cosine_vals.append(scores)
            else:
                cosine_vals.append(scores.get("Cosine", 0))
                euclidean_vals.append(scores.get("Euclidean", 0))
                manhattan_vals.append(scores.get("Manhattan", 0))

        fig, ax = plt.subplots(figsize=(6, 3.5))
        x = np.arange(len(labels))

        ax.bar(x - 0.2, cosine_vals, width=0.2, label="Cosine", color="skyblue")

        if euclidean_vals:
            ax.bar(x, euclidean_vals, width=0.2, label="Euclidean", color="lightgreen")
        if manhattan_vals:
            ax.bar(x + 0.2, manhattan_vals, width=0.2, label="Manhattan", color="salmon")

        ax.set_title(f"{modality} Similarities")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylim(0, 1.1)
        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.4)

        buf = io.BytesIO()
        plt.tight_layout()
        plt.savefig(buf, format="png")
        buf.seek(0)
        figs.append(buf)
        plt.close(fig)

    return figs

# ---------------- Gradio UI ----------------
with gr.Blocks() as demo:
    gr.Markdown("## 🔍 Cross-Modal Similarity Evaluator")

    with gr.Tab("Input"):
        with gr.Tab("Text"):
            text1 = gr.Textbox(label="Text A")
            text2 = gr.Textbox(label="Text B")
            text_models = gr.CheckboxGroup(
                choices=["all-MiniLM-L6-v2", "paraphrase-MiniLM-L3-v2", "distiluse-base-multilingual-cased-v1"],
                label="Select Text Models"
            )

        with gr.Tab("Image"):
            img1 = gr.Image(type="filepath", label="Image A")
            img2 = gr.Image(type="filepath", label="Image B")
            img_models = gr.CheckboxGroup(choices=["CLIP"], label="Select Image Models")

        with gr.Tab("Audio"):
            audio1 = gr.Audio(type="filepath", label="Audio A")
            audio2 = gr.Audio(type="filepath", label="Audio B")
            audio_models = gr.CheckboxGroup(choices=["WAV2VEC"], label="Select Audio Models")

        with gr.Tab("Video"):
            video1 = gr.Video(label="Video A")
            video2 = gr.Video(label="Video B")
            video_models = gr.CheckboxGroup(choices=["CLIP"], label="Select Video Models")

    with gr.Row():
        submit = gr.Button("🔍 Compute Similarity")
        validate_btn = gr.Button("🧪 Validate Model Accuracy")
        clear = gr.Button("🔄 Clear All")

    output_json = gr.JSON(label="Results")
    output_images = gr.Gallery(label="Similarity Graphs", columns=2, rows=2)

    def evaluate_and_plot(text1, text2, img1, img2, audio1, audio2, video1, video2,
                         text_models, img_models, audio_models, video_models):
        sim_data = evaluate_similarities(text1, text2, img1, img2, audio1, audio2, video1, video2,
                                       text_models, img_models, audio_models, video_models)
        buffers = render_similarity_graphs(sim_data)
        images = [Image.open(buf) for buf in buffers]
        return sim_data, images

    def run_validation():
        text_results = validate_text_models()
        image_results = validate_image_model()
        audio_results = validate_audio_model()

        # Combine all validation results
        validation_results = {
            **text_results,
            **image_results,
            **audio_results,
            "Interpretation": {
                "Text Models": "Pearson correlation with human judgments (higher is better)",
                "Image Models": "Intra-class vs inter-class similarity (higher separation is better)",
                "Audio Models": "Same-word vs different-word similarity (higher separation is better)"
            }
        }
        return validation_results

    submit.click(fn=evaluate_and_plot,
             inputs=[text1, text2, img1, img2, audio1, audio2, video1, video2,
                     text_models, img_models, audio_models, video_models],
             outputs=[output_json, output_images])

    validate_btn.click(fn=run_validation, outputs=output_json)

    clear.click(fn=lambda: ("", "", None, None, None, None, None, None, [], [], [], [], None, None),
    inputs=[],
    outputs=[text1, text2, img1, img2, audio1, audio2, video1, video2,
             text_models, img_models, audio_models, video_models, output_json, output_images])


demo.queue()
demo.launch(debug=True)
