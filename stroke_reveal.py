import numpy as np
import torch
from PIL import Image, ImageFilter, ImageDraw
import cv2
from scipy import ndimage


class StrokeRevealNode:
    """
    A ComfyUI node that reveals a static image through an animated pen stroke effect.
    The pen tip follows the mask edge and reveals the image underneath.
    """
    
    BRUSH_ANCHORS = [
        "left_top",
        "right_top",
        "left_bottom",
        "right_bottom",
        "center"
    ]
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reveal_image": ("IMAGE", {
                    "tooltip": "The image to be revealed through the animation"
                }),
                "mask": ("MASK", {
                    "tooltip": "The mask defining the area where the reveal effect takes place"
                }),
                "brush": ("IMAGE", {
                    "tooltip": "The brush/pen image (PNG with transparency) that animates along the reveal path"
                }),
                "num_frames": ("INT", {
                    "default": 100,
                    "min": 2,
                    "max": 500,
                    "step": 1,
                    "tooltip": "Total number of frames in the output animation"
                }),
                "draw_angle": ("FLOAT", {
                    "default": 60.0,
                    "min": 0.0,
                    "max": 360.0,
                    "step": 1.0,
                    "tooltip": "Angle in degrees for the scratch/reveal direction (0=left-to-right, 90=top-to-bottom, 60=diagonal)"
                }),
                "feather_radius": ("INT", {
                    "default": 10,
                    "min": 0,
                    "max": 100,
                    "step": 1,
                    "tooltip": "Blur radius for softening the reveal edge transition"
                }),
                "brush_scale": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 5.0,
                    "step": 0.1,
                    "tooltip": "Scale factor to resize the brush image"
                }),
                "brush_anchor": (cls.BRUSH_ANCHORS, {
                    "default": "left_top",
                    "tooltip": "Which corner of the brush aligns with the drawing point"
                }),
            },
            "optional": {
                "cover_image": ("IMAGE", {
                    "tooltip": "Optional: The image that covers the reveal area initially. If not provided, a white background is used."
                }),
                "brush_mask": ("MASK", {
                    "tooltip": "Optional: Alpha mask for the brush image. If provided, uses this as the brush transparency."
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "execute"
    CATEGORY = "image/animation"

    def tensor_to_pil(self, tensor):
        """Convert a torch tensor to PIL Image."""
        if len(tensor.shape) == 4:
            tensor = tensor[0]
        np_image = (tensor.cpu().numpy() * 255).astype(np.uint8)
        if np_image.shape[-1] == 3:
            return Image.fromarray(np_image, 'RGB')
        elif np_image.shape[-1] == 4:
            return Image.fromarray(np_image, 'RGBA')
        else:
            return Image.fromarray(np_image)

    def pil_to_tensor(self, pil_image):
        """Convert PIL Image to torch tensor."""
        np_image = np.array(pil_image).astype(np.float32) / 255.0
        if len(np_image.shape) == 2:
            np_image = np.stack([np_image] * 3, axis=-1)
        elif np_image.shape[-1] == 4:
            np_image = np_image[:, :, :3]
        return torch.from_numpy(np_image)

    def mask_to_numpy(self, mask):
        """Convert mask tensor to numpy array."""
        if len(mask.shape) == 3:
            mask = mask[0]
        return mask.cpu().numpy()

    def get_reveal_line_points(self, mask_np, angle_deg, progress, width, height):
        """Get points along the current reveal line (the edge between revealed and unrevealed).
        
        Returns points sorted along the reveal line (perpendicular to reveal direction).
        """
        import math
        
        # Convert angle to radians - angle defines sweep direction
        angle_rad = math.radians(angle_deg)
        
        # Direction vector for the sweep
        sweep_dx = math.cos(angle_rad)
        sweep_dy = math.sin(angle_rad)
        
        # Perpendicular direction (along the reveal line)
        line_dx = -math.sin(angle_rad)
        line_dy = math.cos(angle_rad)
        
        # Create coordinate grids
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        # Project each pixel onto the sweep direction
        projection = x_coords * sweep_dx + y_coords * sweep_dy
        
        # Find min and max projections within the MASK (not image corners)
        mask_pixels = mask_np > 0.5
        if not np.any(mask_pixels):
            return []
        
        mask_projections = projection[mask_pixels]
        min_proj = float(np.min(mask_projections))
        max_proj = float(np.max(mask_projections))
        
        if max_proj <= min_proj:
            return []
        
        # Normalize projection to 0-1 range based on mask boundaries
        normalized_proj = (projection - min_proj) / (max_proj - min_proj)
        
        # Find pixels that are on the reveal line (within a small tolerance of current progress)
        tolerance = 0.02  # 2% tolerance for the line width
        on_reveal_line = np.abs(normalized_proj - progress) < tolerance
        
        # Also must be within the mask
        on_reveal_line = on_reveal_line & mask_pixels
        
        # Get coordinates of points on the reveal line
        line_points = []
        ys, xs = np.where(on_reveal_line)
        for x, y in zip(xs, ys):
            line_points.append((int(x), int(y)))
        
        if not line_points:
            return []
        
        # Sort points along the reveal line direction (perpendicular to sweep)
        line_points.sort(key=lambda p: p[0] * line_dx + p[1] * line_dy)
        
        return line_points
    
    def get_brush_position_for_frame(self, mask_np, angle_deg, frame_idx, num_frames, width, height):
        """Get brush position on the current reveal line with cyclic motion.
        
        The brush stays on the current reveal line and moves in a cycle:
        Left edge (0) → 1/3 → 2/3 → Right edge (1) → 1/2 → Left edge → Repeat
        """
        progress = frame_idx / (num_frames - 1) if num_frames > 1 else 1.0
        
        # Get points on the current reveal line
        line_points = self.get_reveal_line_points(mask_np, angle_deg, progress, width, height)
        
        if not line_points:
            return None
        
        total = len(line_points)
        
        # 5-step cycle: 0 → 1/3 → 2/3 → 1 → 1/2 → repeat
        cycle_positions = [0.0, 1/3, 2/3, 1.0, 0.5]
        
        # Each position lasts 2 frames
        frames_per_position = 2
        position_idx = (frame_idx // frames_per_position) % len(cycle_positions)
        
        ratio = cycle_positions[position_idx]
        
        idx = min(int(ratio * (total - 1)), total - 1)
        idx = max(0, idx)  # Ensure non-negative
        return line_points[idx]

    def create_reveal_mask_for_frame(self, mask_np, angle_deg, progress, width, height):
        """
        Create a reveal mask based on the current progress and angle.
        The reveal sweeps in the direction of the angle (0 = left to right).
        Range is based on mask boundaries, not image corners.
        """
        import math
        
        # Convert angle to radians - angle defines sweep direction
        angle_rad = math.radians(angle_deg)
        
        # Direction vector for the sweep (same as brush movement direction)
        sweep_dx = math.cos(angle_rad)
        sweep_dy = math.sin(angle_rad)
        
        # Create coordinate grids
        y_coords, x_coords = np.mgrid[0:height, 0:width]
        
        # Project each pixel onto the sweep direction
        projection = x_coords * sweep_dx + y_coords * sweep_dy
        
        # Find min and max projections within the MASK (not image corners)
        # This ensures reveal starts when mask first appears and ends when mask disappears
        mask_pixels = mask_np > 0.5
        if not np.any(mask_pixels):
            return np.zeros_like(mask_np)
        
        mask_projections = projection[mask_pixels]
        min_proj = float(np.min(mask_projections))
        max_proj = float(np.max(mask_projections))
        
        # Normalize projection to 0-1 range based on mask boundaries
        if max_proj > min_proj:
            normalized_proj = (projection - min_proj) / (max_proj - min_proj)
        else:
            normalized_proj = np.zeros_like(projection)
        
        # Create reveal mask based on progress
        reveal_mask = (normalized_proj <= progress).astype(np.float32)
        
        # Constrain to original mask
        reveal_mask = reveal_mask * mask_np
        
        return reveal_mask

    def apply_feather(self, mask_np, feather_radius):
        """Apply feather effect to blur the edge of the mask."""
        if feather_radius <= 0:
            return mask_np
            
        mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8), 'L')
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather_radius))
        
        return np.array(mask_pil).astype(np.float32) / 255.0

    def create_default_cover(self, width, height):
        """Create a simple white background as default cover."""
        return Image.new('RGB', (width, height), (255, 255, 255))

    def composite_with_brush(self, base_image, brush, position, brush_scale, brush_anchor, brush_mask_pil=None):
        """Composite the brush onto the image at the given position."""
        if position is None:
            return base_image
            
        result = base_image.copy()
        
        brush_width = int(brush.width * brush_scale)
        brush_height = int(brush.height * brush_scale)
        
        if brush_width <= 0 or brush_height <= 0:
            return result
            
        scaled_brush = brush.resize((brush_width, brush_height), Image.LANCZOS)
        
        # Apply mask to brush if provided
        if brush_mask_pil is not None:
            scaled_mask = brush_mask_pil.resize((brush_width, brush_height), Image.LANCZOS)
            # Convert brush to RGBA and apply the mask as alpha
            if scaled_brush.mode != 'RGBA':
                scaled_brush = scaled_brush.convert('RGBA')
            # Get RGB channels from brush and use mask as alpha
            r, g, b, _ = scaled_brush.split()
            scaled_brush = Image.merge('RGBA', (r, g, b, scaled_mask))
        elif scaled_brush.mode != 'RGBA':
            scaled_brush = scaled_brush.convert('RGBA')
        
        # Calculate paste position based on anchor point
        # The anchor point of the brush is placed at the drawing position
        if brush_anchor == "left_top":
            paste_x = position[0]
            paste_y = position[1]
        elif brush_anchor == "right_top":
            paste_x = position[0] - brush_width
            paste_y = position[1]
        elif brush_anchor == "left_bottom":
            paste_x = position[0]
            paste_y = position[1] - brush_height
        elif brush_anchor == "right_bottom":
            paste_x = position[0] - brush_width
            paste_y = position[1] - brush_height
        elif brush_anchor == "center":
            paste_x = position[0] - brush_width // 2
            paste_y = position[1] - brush_height // 2
        else:
            paste_x = position[0]
            paste_y = position[1]
        
        if result.mode != 'RGBA':
            result = result.convert('RGBA')
        
        temp_layer = Image.new('RGBA', result.size, (0, 0, 0, 0))
        temp_layer.paste(scaled_brush, (paste_x, paste_y), scaled_brush)
        
        result = Image.alpha_composite(result, temp_layer)
        
        return result.convert('RGB')

    def execute(self, reveal_image, mask, brush, num_frames, 
                draw_angle, feather_radius, brush_scale, brush_anchor, 
                cover_image=None, brush_mask=None):
        """Execute the stroke reveal effect."""
        
        reveal_pil = self.tensor_to_pil(reveal_image)
        brush_pil = self.tensor_to_pil(brush)
        mask_np = self.mask_to_numpy(mask)
        
        # Convert brush_mask to PIL if provided
        brush_mask_pil = None
        if brush_mask is not None:
            brush_mask_np = self.mask_to_numpy(brush_mask)
            brush_mask_pil = Image.fromarray((brush_mask_np * 255).astype(np.uint8), 'L')
        
        width, height = reveal_pil.size
        
        # Handle cover_image: use provided image or create blueprint grid
        if cover_image is not None:
            cover_pil = self.tensor_to_pil(cover_image)
            cover_width, cover_height = cover_pil.size
            
            # Validate dimensions
            if cover_width != width or cover_height != height:
                raise ValueError(
                    f"Cover image dimensions ({cover_width}x{cover_height}) must match "
                    f"reveal image dimensions ({width}x{height}). "
                    f"Please resize the cover image to match."
                )
        else:
            # Create white background as default cover
            cover_pil = self.create_default_cover(width, height)
        
        if mask_np.shape[0] != height or mask_np.shape[1] != width:
            mask_pil = Image.fromarray((mask_np * 255).astype(np.uint8), 'L')
            mask_pil = mask_pil.resize((width, height), Image.LANCZOS)
            mask_np = np.array(mask_pil).astype(np.float32) / 255.0
        
        if brush_pil.mode != 'RGBA':
            brush_pil = brush_pil.convert('RGBA')
        
        frames = []
        
        for frame_idx in range(num_frames):
            progress = frame_idx / (num_frames - 1) if num_frames > 1 else 1.0
            
            reveal_mask = self.create_reveal_mask_for_frame(
                mask_np, draw_angle, progress, width, height
            )
            
            # Start with the reveal image as base
            reveal_np = np.array(reveal_pil).astype(np.float32)
            cover_np = np.array(cover_pil).astype(np.float32)
            
            # Calculate the area that should show cover (inside mask but not yet revealed)
            # unrevealed_mask = areas inside mask that haven't been revealed yet
            unrevealed_mask = mask_np - reveal_mask
            unrevealed_mask = np.clip(unrevealed_mask, 0, 1)
            
            # Apply feather to the unrevealed mask edge for smooth blending
            feathered_unrevealed = self.apply_feather(unrevealed_mask, feather_radius)
            
            # IMPORTANT: Constrain the feathered mask to stay within the original mask boundary
            # This prevents the cover from bleeding outside the mask area
            feathered_unrevealed = feathered_unrevealed * mask_np
            
            # Compositing logic:
            # - Base layer: reveal_image (shown everywhere)
            # - On top: cover_image (only in unrevealed areas within the mask)
            # result = reveal_image * (1 - cover_alpha) + cover_image * cover_alpha
            # where cover_alpha = feathered_unrevealed (constrained to mask)
            feathered_unrevealed_3d = feathered_unrevealed[:, :, np.newaxis]
            
            result_np = (
                reveal_np * (1.0 - feathered_unrevealed_3d) +
                cover_np * feathered_unrevealed_3d
            )
            
            result_np = np.clip(result_np, 0, 255).astype(np.uint8)
            result_pil = Image.fromarray(result_np, 'RGB')
            
            if progress < 1.0:
                brush_position = self.get_brush_position_for_frame(
                    mask_np, draw_angle, frame_idx, num_frames, width, height
                )
                result_pil = self.composite_with_brush(result_pil, brush_pil, brush_position, brush_scale, brush_anchor, brush_mask_pil)
            
            frame_tensor = self.pil_to_tensor(result_pil)
            frames.append(frame_tensor)
        
        result = torch.stack(frames, dim=0)
        
        return (result,)


NODE_CLASS_MAPPINGS = {
    "StrokeReveal": StrokeRevealNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StrokeReveal": "Stroke Reveal Animation"
}
