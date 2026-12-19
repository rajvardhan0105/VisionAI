# Contributing to VisionAI

Thank you for your interest in contributing to **VisionAI**. Contributions that improve accuracy, accessibility, performance, documentation, or test coverage are welcome.

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/rajvardhan0105/VisionAI.git
   cd VisionAI
   ```
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` if you want to customize runtime settings.
4. Run the test suite:
   ```bash
   pytest tests/test_visionai.py -v
   ```

## Guidelines

- Keep changes focused, modular, and type-annotated.
- Preserve keyboard navigation, ARIA live announcements, font scaling, and high-contrast accessibility support for any UI updates.
- Do not commit `.env` files, generated session reports, model weights, or temporary audio files.
- Verify unit tests pass locally before opening a pull request.

## Pull Request Process

1. Create a feature branch (`git checkout -b feat/short-description`).
2. Commit your changes with a clear, concise message.
3. Open a pull request describing the motivation, changes made, and verification steps.
