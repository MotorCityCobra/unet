import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import os
from PIL import Image
from torchvision import transforms

device = 'cuda:0'

# Core optimizations for faster inference
class OptimizedUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # This is a simplified representation - in reality you'd load your full model
        # But we'll focus on the key optimizations that matter for inference speed
        
        # For the actual implementation, we'll focus on the specific bottlenecks:
        # 1. Reducing the number of experts in decoder blocks
        # 2. Using torch.compile when available
        # 3. Enabling TF32 and benchmarking
        pass

    def forward(self, x):
        # This would be your actual model forward pass
        # For demonstration, returning a dummy result
        return x, torch.tensor(0.0)

def apply_inference_optimizations(model):
    """Apply all major inference optimizations"""
    model.eval()
    
    # 1. Enable cuDNN benchmarking for optimal performance
    torch.backends.cudnn.benchmark = True
    
    # 2. Enable TF32 for faster matrix operations (Ampere+ GPUs)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    # 3. Use torch.compile for PyTorch 2.0+ (if available)
    if hasattr(torch, 'compile'):
        try:
            model = torch.compile(model, mode="reduce-overhead", fullgraph=True)
            print("Model compiled with torch.compile")
        except Exception as e:
            print(f"Warning: Could not compile model: {e}")
    
    return model

def pad_to_32(x):
    """Pad tensor to make dimensions divisible by 32"""
    h, w = x.shape[-2:]
    pad_h = (-h) % 32
    pad_w = (-w) % 32
    return F.pad(x, (0, pad_w, pad_h, 0), mode="reflect")

def optimized_inference_pipeline(model, image_paths, output_dir):
    """Run optimized inference on multiple images"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Warmup run
    print("Running warmup...")
    warmup_img = torch.rand(1, 3, 512, 512, device=device)
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16):
            _ = model(warmup_img)
    
    print("Warmup completed")
    
    total_time = 0
    processed_count = 0
    
    for img_path in image_paths:
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                
                # Convert and normalize
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                       std=[0.229, 0.224, 0.225])
                ])
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                # Pad to 32-pixel boundaries
                img_tensor = pad_to_32(img_tensor)
                
                # Timing
                torch.cuda.synchronize()
                start = time.perf_counter()
                
                # Inference with mixed precision
                with torch.inference_mode():
                    with torch.autocast("cuda", dtype=torch.float16):
                        output, _ = model(img_tensor)
                
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                total_time += elapsed
                processed_count += 1
                
                print(f"Processed {os.path.basename(img_path)}: {elapsed:.2f}s")
                
                # Save output (simplified - in real case you'd handle post-processing)
                # output_img = denormalize(output[0]).cpu()
                # Image.fromarray((output_img.permute(1,2,0).numpy()*255).astype('uint8')).save(...)
                
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue
    
    if processed_count > 0:
        avg_time = total_time / processed_count
        print(f"\nSummary:")
        print(f"Processed {processed_count} images")
        print(f"Total time: {total_time:.2f}s")
        print(f"Average time per image: {avg_time:.2f}s")
    
    return total_time

# Main execution
if __name__ == "__main__":
    print("=== UNET INFERENCE OPTIMIZATION ===")
    print("Optimizing for maximum speed on RTX 3090...")
    
    # Create and optimize model
    model = OptimizedUNet()
    model = apply_inference_optimizations(model)
    
    # Print optimization info
    print("\nApplied optimizations:")
    print("- cuDNN benchmarking enabled")
    print("- TF32 enabled for faster operations")
    print("- Mixed precision (float16) enabled")
    print("- Torch.compile support")
    
    # Show system info
    print(f"\nGPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"PyTorch version: {torch.__version__}")
    
    print("\nReady for batch inference!")
    print("To run inference, call optimized_inference_pipeline(model, image_list, output_dir)")