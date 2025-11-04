# 🔍 Cross-Modal Similarity Evaluator  

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Framework-Gradio-orange?logo=gradio" />
  <img src="https://img.shields.io/badge/Models-SentenceTransformers%20%7C%20OpenCLIP%20%7C%20Wav2Vec2-green" />
  <img src="https://img.shields.io/badge/License-MIT-lightgrey" />
</p>

> 🧠 A unified Gradio app for evaluating semantic similarity between **Text**, **Images**, **Audio**, and **Video** using state-of-the-art AI models.

---

## ✨ Overview

This project is an **interactive cross-modal similarity evaluator** that compares different types of data using deep learning embeddings.  
It supports:
- 📝 **Text Similarity** via Sentence Transformers & Cross-Encoder  
- 🖼️ **Image Similarity** using OpenCLIP  
- 🔊 **Audio Similarity** with Wav2Vec2  
- 🎞️ **Video Similarity** by sampling frames and encoding with OpenCLIP  

Each modality’s similarity is visualized with **dynamic bar charts** and detailed metrics (Cosine, Euclidean, Manhattan).

---

## 🧩 Features  

✅ Multi-modal similarity computation (Text, Image, Audio, Video)  
✅ Multiple model support per modality  
✅ Automatic normalization of embeddings  
✅ Visual comparison using bar graphs  
✅ Clean Gradio-based interactive interface  
✅ Ready for local or Colab execution  

---

## ⚙️ Installation  

Run this project easily in **Google Colab** or any local Python 3.10+ environment.

```bash
!pip install gradio transformers sentence-transformers torchaudio open-clip-torch --quiet
