"""
Unit tests for Food Recognition and Calorie Estimation project.
Tests model creation, loading, and inference functionality.

Run with: pytest test_model.py -v
"""

import os
import pytest
import torch
from PIL import Image
import tempfile

import config
import utils


class TestUtils:
    """Test utility functions."""
    
    def test_get_device(self):
        """Test device detection."""
        device = utils.get_device()
        assert device is not None
        assert isinstance(device, torch.device)
    
    def test_device_type(self):
        """Test device is either cuda or cpu."""
        device = utils.get_device()
        assert str(device) in ['cpu', 'cuda', 'cuda:0']
    
    def test_create_model(self):
        """Test model creation."""
        model = utils.create_model(num_classes=config.NUM_CLASSES)
        assert model is not None
        assert hasattr(model, 'fc')
        assert model.fc.out_features == config.NUM_CLASSES
    
    def test_model_parameters(self):
        """Test model has correct number of parameters."""
        model = utils.create_model()
        params = sum(p.numel() for p in model.parameters())
        assert params > 0
        # ResNet18 should have ~11M parameters
        assert params > 1_000_000


class TestTransforms:
    """Test data transformation pipeline."""
    
    def test_train_transforms(self):
        """Test training transforms creation."""
        transform = utils.get_transforms(train=True)
        assert transform is not None
    
    def test_test_transforms(self):
        """Test test transforms creation."""
        transform = utils.get_transforms(train=False)
        assert transform is not None
    
    def test_transform_output_shape(self):
        """Test transforms produce correct tensor shape."""
        # Create dummy image
        img = Image.new('RGB', (256, 256), color='red')
        
        transform = utils.get_transforms(train=False)
        tensor = transform(img)
        
        assert tensor.shape == (3, config.INPUT_SIZE, config.INPUT_SIZE)


class TestConfig:
    """Test configuration values."""
    
    def test_config_num_classes(self):
        """Test number of classes is correct."""
        assert config.NUM_CLASSES == 11
    
    def test_config_food_classes_count(self):
        """Test food classes list length."""
        assert len(config.FOOD_CLASSES) == config.NUM_CLASSES
    
    def test_config_calorie_map_completeness(self):
        """Test all classes have calorie mapping."""
        for food_class in config.FOOD_CLASSES:
            assert food_class in config.CALORIE_MAP
    
    def test_config_input_size(self):
        """Test input size matches ResNet requirement."""
        assert config.INPUT_SIZE == 224
    
    def test_batch_size_positive(self):
        """Test batch size is positive."""
        assert config.BATCH_SIZE > 0
    
    def test_learning_rate_positive(self):
        """Test learning rate is positive."""
        assert config.LEARNING_RATE > 0
    
    def test_num_epochs_positive(self):
        """Test num epochs is positive."""
        assert config.NUM_EPOCHS > 0


class TestPrediction:
    """Test prediction functionality."""
    
    @pytest.fixture
    def temp_image(self):
        """Create temporary test image."""
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            img = Image.new('RGB', (256, 256), color='blue')
            img.save(f.name)
            yield f.name
            os.unlink(f.name)
    
    def test_predict_function_exists(self):
        """Test predict_single_image function exists."""
        assert hasattr(utils, 'predict_single_image')
        assert callable(utils.predict_single_image)
    
    def test_predict_image_not_found(self, temp_image):
        """Test error handling for missing image."""
        device = utils.get_device()
        model = utils.create_model()
        model = model.to(device)
        model.eval()
        
        with pytest.raises(FileNotFoundError):
            utils.predict_single_image(
                "nonexistent_image.jpg",
                model,
                config.FOOD_CLASSES,
                device
            )
    
    def test_predict_invalid_image(self, temp_image):
        """Test error handling for invalid image file."""
        device = utils.get_device()
        model = utils.create_model()
        model = model.to(device)
        model.eval()
        
        # Create invalid image file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as f:
            f.write(b"not a valid image")
            invalid_path = f.name
        
        try:
            with pytest.raises(ValueError):
                utils.predict_single_image(
                    invalid_path,
                    model,
                    config.FOOD_CLASSES,
                    device
                )
        finally:
            os.unlink(invalid_path)


class TestModelSaving:
    """Test model saving and loading."""
    
    def test_save_model(self):
        """Test model saving functionality."""
        model = utils.create_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "test_model.pth")
            utils.save_model(model, save_path)
            assert os.path.exists(save_path)
    
    def test_load_model_file_not_found(self):
        """Test error handling for missing model file."""
        device = torch.device('cpu')
        
        with pytest.raises(FileNotFoundError):
            utils.load_model("nonexistent_model.pth", device=device)


class TestDatasetCheck:
    """Test dataset validation."""
    
    def test_check_dataset_returns_dict(self):
        """Test check_dataset returns dictionary."""
        stats = utils.check_dataset()
        assert isinstance(stats, dict)
    
    def test_check_dataset_keys(self):
        """Test check_dataset has expected keys."""
        stats = utils.check_dataset()
        assert 'train_count' in stats
        assert 'test_count' in stats
        assert 'classes' in stats
        assert 'status' in stats


class TestIntegration:
    """Integration tests."""
    
    def test_model_forward_pass(self):
        """Test model can perform forward pass."""
        device = utils.get_device()
        model = utils.create_model(num_classes=config.NUM_CLASSES)
        model = model.to(device)
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, config.INPUT_SIZE, config.INPUT_SIZE)
        dummy_input = dummy_input.to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        assert output.shape == (1, config.NUM_CLASSES)
    
    def test_model_output_shape(self):
        """Test model output shape."""
        device = utils.get_device()
        model = utils.create_model(num_classes=config.NUM_CLASSES)
        model = model.to(device)
        model.eval()
        
        batch_size = 4
        dummy_input = torch.randn(batch_size, 3, config.INPUT_SIZE, config.INPUT_SIZE)
        dummy_input = dummy_input.to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        assert output.shape == (batch_size, config.NUM_CLASSES)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
