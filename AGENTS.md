# AGENTS.md

## 1. Goal

Build a custom PyTorch implementation of the YOLOv5 object detection framework including:
- model architecture
- data augmentation
- loss computation
- training
- evaluation
- inference

## 2. Project Structure

- `nn/`: model architecture, backbone, neck, head, and detection wrapper
- `data/`: dataset loading and augmentation pipeline
- `loss/`: assigner and detection loss implementation
- `tools/`: utility functions for metrics, decoding, general helpers, and torch helpers
- `weights/`: model artifacts and exported files, treat as generated assets unless the user explicitly asks otherwise
- `docs/`: documentation and guidelines

## 3. Build Strategy (IMPORTANT)

- Build the project step by step (NOT all at once)
- Each step must run correctly before moving on
- Prefer minimal working version first, then improve

## 4. Rules

- Follow PEP 8
- Keep code simple and modular
- Do NOT introduce unnecessary dependencies
- Do NOT refactor unrelated modules

## 5. When unsure

- ask for clarification
- or propose a small plan first

DO NOT generate large speculative code. 