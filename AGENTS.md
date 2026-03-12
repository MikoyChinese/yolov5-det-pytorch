# AGENTS.md

## 1. Project Overview

This repository contains a PyTorch implementation of the YOLOv5 object detection framework.
The project is structured as a modular detection system including:
- model architecture
- dataset pipeline
- loss computation
- training engine
- evaluation metrics
- inference utilities

Primary entry points:
- Main training entrypoint: `train.py`
- Main evaluation entrypoint: `evaluate.py`
- Main inference entrypoint: `predict.py`
- Model export entrypoint: `export.py`

The implementation focuses on:
- clean modular architecture
- clear separation of responsibilities
- compatibility with YOLOv5-style detection

## 2. Code Organization

- `nn/`: model architecture, backbone, neck, head, and detection wrapper
- `data/`: dataset loading and augmentation pipeline
- `loss/`: assigner and detection loss implementation
- `tools/`: utility functions for metrics, decoding, general helpers, and torch helpers
- `config/`: class lists and config files
- `weights/`: model artifacts and exported files, treat as generated assets unless the user explicitly asks otherwise
- `docs/`: Documentation and prompt templates for LLM agents
