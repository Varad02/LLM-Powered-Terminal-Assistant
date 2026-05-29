# DEMO

This project can be installed and run locally using pip.

## Option 1: Install from pip package

```bash
pip install unix-tutor
```

Then run either interface:

```bash
unix-tutor
# or
unix-tutor-ui
```

## Prerequisite: Ollama

The tool uses a local Ollama model. Install Ollama, then run:

```bash
ollama pull qwen2.5:7b
ollama serve
```

## Option 2: Build and run from source

```bash
git clone https://github.com/ucsd-cse-genai-programming-sp26/ucsd-cse-genai-programming-sp26-04-student-choice-04-student-choice.git
cd ucsd-cse-genai-programming-sp26-04-student-choice-04-student-choice
python -m venv .venv
source .venv/bin/activate
pip install -e .
unix-tutor
```
