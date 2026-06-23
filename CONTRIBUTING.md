# Contributing to Food Recognition and Calorie Estimation

Thank you for your interest in contributing to this project! We welcome contributions from the community.

## How to Contribute

### Reporting Bugs
1. Check the [Issues](https://github.com/yourusername/food-recognition-calorie-estimator/issues) page to ensure the bug hasn't been reported
2. If not found, open a new issue with:
   - Clear description of the bug
   - Steps to reproduce
   - Expected vs. actual behavior
   - Python/PyTorch version information

### Suggesting Enhancements
1. Use GitHub Issues to propose new features
2. Provide clear use cases and examples
3. Explain why this enhancement would be useful

### Submitting Pull Requests

1. **Fork the Repository**
   ```bash
   git clone https://github.com/yourusername/food-recognition-calorie-estimator.git
   cd food-recognition-calorie-estimator
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/your-feature-name
   ```

3. **Make Your Changes**
   - Keep commits atomic and well-documented
   - Follow PEP 8 style guidelines
   - Add type hints to new functions
   - Include docstrings for all functions/classes

4. **Write Tests**
   ```bash
   # Add tests for your changes
   pytest tests/
   ```

5. **Commit and Push**
   ```bash
   git add .
   git commit -m "Add descriptive commit message"
   git push origin feature/your-feature-name
   ```

6. **Open a Pull Request**
   - Provide clear description of changes
   - Reference related issues
   - Ensure tests pass

## Code Style Guidelines

### Python Style
- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use meaningful variable names
- Keep functions focused and concise
- Add type hints: `def func(param: int) -> str:`

### Documentation
```python
def example_function(param: str) -> bool:
    """
    Brief one-line description.
    
    Longer description if needed, explaining the function's purpose,
    behavior, and any important details.
    
    Args:
        param (str): Description of the parameter
        
    Returns:
        bool: Description of return value
        
    Raises:
        ValueError: When/why this error is raised
    """
    pass
```

### Commit Messages
- Use clear, descriptive messages
- Start with a verb: "Add", "Fix", "Update", "Refactor"
- Keep first line under 50 characters
- Example: `"Add confidence scores to predictions"`

## Development Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies with dev tools
pip install -r requirements.txt
pip install pytest pytest-cov

# Run tests
pytest

# Format code
pip install black
black *.py

# Lint code
pip install flake8
flake8 *.py
```

## Testing

All contributions should include tests:

```python
# test_utils.py
def test_get_device():
    """Test device detection"""
    device = get_device()
    assert device is not None
    
def test_load_model():
    """Test model loading"""
    model = load_model("models/food_classifier.pth")
    assert model is not None
```

Run tests with:
```bash
pytest tests/ -v
```

## Pull Request Process

1. Update README.md if adding features
2. Update CHANGELOG.md with notable changes
3. Ensure all tests pass
4. Request review from maintainers
5. Address feedback and comments
6. Merge after approval

## Community Standards

- Be respectful and constructive
- Welcome diverse perspectives
- Help others learn and grow
- Report issues responsibly
- Give credit where due

## Questions?

Feel free to:
- Open an issue for questions
- Join our discussions
- Email maintainers for sensitive topics

---

Thank you for contributing! Your efforts help improve this project for everyone. 🎉
