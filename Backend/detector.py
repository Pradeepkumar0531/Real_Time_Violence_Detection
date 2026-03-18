"""
Violence Detection Module using Hugging Face VideoMAE
Loads fine-tuned VideoMAE model from local or Hugging Face Hub.
Supports custom fine-tuned models stored in Backend/model/ folder.
Optimized with fast NumPy-based preprocessing and reduced frame resolution.
Includes score smoothing to reduce noise and false positives.
"""

import numpy as np
import cv2
import torch
import gc  # For memory cleanup
from collections import deque
from transformers import VideoMAEForVideoClassification
from pathlib import Path


class ViolenceDetector:
    """Handles violence detection using VideoMAE model (local fine-tuned or from Hugging Face)."""
    
    def __init__(self, model_name="auto", smoothing_window=5, use_cpu=True, input_resolution=224):
        """
        Initialize the detector with VideoMAE model.
        
        Supports loading from:
        1. Local fine-tuned model (Backend/model/videomae/) - PREFERRED
        2. Hugging Face Hub (Nikeytas/videomae-crime-detector-ultra-v1) - FALLBACK
        
        Args:
            model_name (str): 
                - "auto" (default): Auto-detect local model, fallback to Hugging Face
                - "local": Force local model only
                - "huggingface" or model ID: Use specific Hugging Face model
            smoothing_window (int): Window size for score smoothing (default 5)
            use_cpu (bool): Force CPU mode to prevent memory issues (default True)
            input_resolution (int): DEPRECATED - VideoMAE only accepts 224×224 (ignored)
        """
        self.model_name = model_name
        self.model = None
        self.model_source = None  # Track where model was loaded from
        
        # Force CPU mode to prevent crashes on resource-limited systems
        if use_cpu:
            self.device = torch.device("cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # VideoMAE model REQUIRES 224×224 - it does not support variable input sizes
        # The input_resolution parameter is ignored for compatibility
        self.input_resolution = 224  # FIXED: VideoMAE only supports 224×224
        self.model_default_resolution = 224  # Model was designed for 224x224
        
        # Score smoothing window
        self.smoothing_window = smoothing_window
        self.score_history = deque(maxlen=smoothing_window)
        
        # Determine model path
        self.local_model_path = Path(__file__).parent / "model" / "videomae"
        self.huggingface_model_id = "Nikeytas/videomae-crime-detector-ultra-v1"
        
        self.load_model()

        
    def load_model(self):
        """Load VideoMAE model from local or Hugging Face with intelligent fallback."""
        try:
            print("⏳ Loading VideoMAE model...")
            
            # Determine which model to load
            model_path = None
            
            if self.model_name == "auto":
                # Try local first, then Hugging Face
                if self.local_model_path.exists():
                    model_path = self.local_model_path
                    print(f"  📁 Local fine-tuned model found at {model_path}")
                else:
                    print(f"  ℹ Local model not found, will use Hugging Face Hub")
                    model_path = self.huggingface_model_id
            
            elif self.model_name == "local":
                # Force local only
                if not self.local_model_path.exists():
                    raise FileNotFoundError(f"Local model not found at {self.local_model_path}")
                model_path = self.local_model_path
                print(f"  📁 Using local fine-tuned model from {model_path}")
            
            else:
                # Use specified model name (could be local path or HF model ID)
                if Path(self.model_name).exists():
                    model_path = self.model_name
                    print(f"  📁 Using model from path: {model_path}")
                else:
                    model_path = self.model_name
                    print(f"  🌐 Using Hugging Face model: {model_path}")
            
            # Load model with memory optimizations
            torch_dtype = torch.float32 if self.device.type == "cpu" else torch.float16
            
            self.model = VideoMAEForVideoClassification.from_pretrained(
                str(model_path),  # Convert Path to string if needed
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,     # Load model progressively to reduce peak memory
                device_map=None  # Don't use device_map on CPU to avoid issues
            )
            
            self.model.to(self.device)
            self.model.eval()
            
            # Determine source
            if isinstance(model_path, Path):
                self.model_source = f"Local fine-tuned ({model_path.name})"
            else:
                self.model_source = f"Hugging Face Hub ({model_path})"
            
            resolution_info = f"{self.input_resolution}×{self.input_resolution}"
            if self.input_resolution != self.model_default_resolution:
                resolution_info += f" (downscaled from {self.model_default_resolution}×{self.model_default_resolution} for speed)"
            
            print(f"✓ Model loaded successfully!")
            print(f"  Source: {self.model_source}")
            print(f"  Device: {self.device}")
            print(f"  Precision: {'float32 (CPU)' if self.device.type == 'cpu' else 'float16 (GPU) (memory-optimized)'}")
            print(f"  Input Resolution: {resolution_info}")
            
        except Exception as e:
            print(f"⚠ Error loading model: {e}")
            print(f"  Tried local path: {self.local_model_path}")
            print(f"  Tried Hugging Face: {self.huggingface_model_id}")
            print("  Please ensure the fine-tuned model is properly saved in Backend/model/videomae/")
            import traceback
            traceback.print_exc()
    
    def preprocess_frames(self, frames):
        """
        Fast NumPy-optimized preprocessing for VideoMAE model input.
        Optimized for 8-frame input sequences (padded to 16 for model compatibility).
        
        VIDEO MODEL REQUIREMENT:
        - Model trained on 16 frames (num_frames=16 in config)
        - Optimization: Collect 8 frames, pad to 16 by frame duplication
        - This reduces memory and computation while maintaining model accuracy
        
        Args:
            frames (list): List of frames (numpy arrays) in BGR format (OpenCV)
                          Optimized for 8-frame sequences (automatically padded to 16)
            
        Returns:
            torch.Tensor: Preprocessed frames with shape (1, 3, 16, resolution, resolution)
        """
        # Target size based on detection mode
        target_size = self.input_resolution
        num_input_frames = len(frames)
        
        print(f"Preprocessing {num_input_frames} frames at {target_size}×{target_size} resolution")
        
        # Pad 8 frames to 16 by duplicating frames: [f1,f2,f3,f4,f5,f6,f7,f8] -> [f1,f2,f3,f4,f5,f6,f7,f8,f8,f7,f6,f5,f4,f3,f2,f1]
        # This maintains temporal context while meeting model's 16-frame requirement
        padded_frames = frames.copy()
        if num_input_frames < 16:
            # Reverse and append to pad to 16 frames
            remaining = 16 - num_input_frames
            # Pad by repeating last frame and mirroring
            for i in range(remaining):
                idx = min(num_input_frames - 1 - i, num_input_frames - 1)
                padded_frames.append(frames[idx])
            print(f"  ⚡ Optimization: Padded {num_input_frames} frames to 16 for model inference")
        
        # Pre-allocate array for padded frames: (16, resolution, resolution, 3)
        processed = np.zeros((16, target_size, target_size, 3), dtype=np.float32)
        
        # Vectorized frame processing
        for i, frame in enumerate(padded_frames):
            # Resize using OpenCV (faster than PIL)
            resized = cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
            
            # Convert BGR to RGB in one step
            rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            
            # Normalize to [0, 1] using vectorized operation
            processed[i] = rgb_frame.astype(np.float32) / 255.0
        
        print(f"  Processed array shape: {processed.shape} | Value range: [{processed.min():.4f}, {processed.max():.4f}]")
        
        # Convert to torch tensor and reshape to (1, 16, resolution, resolution, 3)
        # Then transpose to (1, 16, 3, resolution, resolution) for VideoMAE compatibility
        tensor = torch.from_numpy(processed).unsqueeze(0)  # Shape: (1, 16, resolution, resolution, 3)
        tensor = tensor.permute(0, 1, 4, 2, 3)  # Shape: (1, 16, 3, resolution, resolution)
        
        print(f"  Final tensor shape: {tensor.shape} | dtype: {tensor.dtype}")
        
        return {"pixel_values": tensor}
    
    def smooth_score(self, raw_score):
        """
        Apply exponential moving average smoothing to reduce noise and false positives.
        
        Args:
            raw_score (float): Raw prediction score from the model
            
        Returns:
            float: Smoothed score (average of recent scores)
        """
        # Add raw score to history
        self.score_history.append(raw_score)
        
        # Return average of all scores in the window
        smoothed = np.mean(list(self.score_history))
        
        # Debug logging: show raw vs smoothed
        print(f"  Raw Score: {raw_score:.6f} | Smoothing Window ({len(self.score_history)}/{self.smoothing_window}): {[f'{s:.4f}' for s in list(self.score_history)[-3:]]} | Smoothed: {smoothed:.6f}")
        
        return smoothed
    
    def reset_smoothing(self):
        """Reset the score history for a new video sequence."""
        self.score_history.clear()
    
    def predict_violence(self, frames):
        """
        Predict violence score for a sequence of frames with score smoothing.
        Applies rolling average smoothing to reduce noise and false positives.
        
        Args:
            frames (list): List of frames (numpy arrays)
            
        Returns:
            float: Smoothed violence score between 0 and 1
        """
        if self.model is None:
            print("⚠ Model not loaded. Cannot make predictions.")
            return 0.0
        
        print(f"\n🔍 Making prediction with {len(frames)} frames...")
        
        try:
            # Fast preprocessing with optimized NumPy operations
            inputs = self.preprocess_frames(frames)
            
            # Move inputs to device with proper dtype
            input_dtype = torch.float32 if self.device.type == "cpu" else torch.float16
            pixel_values = inputs["pixel_values"].to(self.device, dtype=input_dtype)
            
            # Make prediction with no gradient computation
            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
            
            # Extract logits and compute probabilities
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            
            # Debug: Show model output shape and values
            print(f"  Model Output Shape: {logits.shape} | Probabilities Shape: {probabilities.shape}")
            print(f"  Logits: {logits}")
            print(f"  Probabilities: {probabilities}")
            
            # Get raw violence classification score
            if probabilities.shape[-1] == 2:
                # Binary classification: class 1 is violence
                raw_score = float(probabilities[0][1])
                print(f"  Class 0 (Normal): {float(probabilities[0][0]):.6f} | Class 1 (Violence): {raw_score:.6f}")
            else:
                # Multi-class: take max probability
                raw_score = float(probabilities[0].max())
                class_idx = int(probabilities[0].argmax())
                print(f"  Multi-class mode: Class {class_idx} with probability {raw_score:.6f}")
            
            # Clamp raw score to [0, 1]
            raw_score = max(0.0, min(1.0, raw_score))
            
            # Apply score smoothing to reduce noise
            smoothed_score = self.smooth_score(raw_score)
            
            # Clean up GPU memory if using CUDA
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Clean up tensors and free memory
            del inputs, pixel_values, outputs, logits, probabilities
            
            # Force garbage collection to free Python memory
            gc.collect()
            
            return smoothed_score
            
        except Exception as e:
            print(f"⚠ Prediction error: {e}")
            import traceback
            traceback.print_exc()
            # Clean up on error
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            return 0.0


# Module-level convenience functions
_detector = None


def initialize_detector(model_name="auto", smoothing_window=5, input_resolution=224):
    """
    Initialize the global violence detector instance.
    
    Intelligently loads the best available model:
    1. Local fine-tuned model (Backend/model/videomae/) - if available
    2. Hugging Face Hub (Nikeytas/videomae-crime-detector-ultra-v1) - fallback
    
    Args:
        model_name (str): Model selection strategy or path
            - "auto" (default): Auto-detect local, fallback to Hugging Face
            - "local": Force load from Backend/model/videomae/
            - "huggingface": Use Hugging Face Hub model
            - Custom path: Load from specified directory or HF model ID
        smoothing_window (int): Window size for score smoothing (default 5)
        input_resolution (int): DEPRECATED - Always uses 224×224 (VideoMAE requirement)
            This parameter is kept for backward compatibility but is ignored.
    
    Returns:
        ViolenceDetector: Initialized detector instance
    """
    global _detector
    # NOTE: input_resolution parameter is ignored; always uses 224×224 for VideoMAE compatibility
    _detector = ViolenceDetector(model_name, smoothing_window)
    return _detector


def preprocess_frames(frames):
    """Preprocess frames using the global detector instance."""
    if _detector is None:
        initialize_detector()
    return _detector.preprocess_frames(frames)


def predict_violence(frames):
    """Predict violence score using the global detector instance with smoothing."""
    if _detector is None:
        initialize_detector()
    return _detector.predict_violence(frames)


def reset_smoothing():
    """Reset the score smoothing history."""
    if _detector is not None:
        _detector.reset_smoothing()


def get_smoothing_window():
    """Get the current smoothing window size."""
    if _detector is not None:
        return _detector.smoothing_window
    return 0

def get_model_info():
    """
    Get information about the loaded model.
    
    Returns:
        dict: Model information including source, device, resolution, etc.
    """
    if _detector is None:
        initialize_detector()
    
    return {
        "source": getattr(_detector, "model_source", "Unknown"),
        "device": str(_detector.device),
        "resolution": _detector.input_resolution,
        "smoothing_window": _detector.smoothing_window,
        "default_resolution": _detector.model_default_resolution,
    }
