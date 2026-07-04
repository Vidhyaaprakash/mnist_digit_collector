import numpy as np
from dataclasses import dataclass

@dataclass
class ValidationResult:
    passed: bool
    severity: str
    message: str

class ImageValidator:
    def validate(self, raw_canvas, mnist_image, canvas_size, history):
        results = []
        
        # 1. EMPTY CHECK (FIXED): Only look at the RGB channels (ignore the Alpha channel)
        # If the sum of the colors is extremely low, they haven't drawn anything.
        if raw_canvas is None or np.sum(raw_canvas[:, :, :3]) < 5000:
            results.append(ValidationResult(
                passed=False, 
                severity="error", 
                message="The canvas is empty (or you barely drew anything)! Please draw a clear digit."
            ))
            return results # Stop checking to prevent math errors on empty arrays

        # 2. DUPLICATE CHECK: Prevent lazy user submissions
        if history and mnist_image is not None:
            last_submission = history[-1]
            
            # Check for an EXACT match (They somehow bypassed the clear canvas)
            if np.array_equal(mnist_image, last_submission):
                results.append(ValidationResult(
                    passed=False,
                    severity="error",
                    message="You haven't changed the drawing! Please clear the canvas and draw a new digit."
                ))
            else:
                # Check for HIGH SIMILARITY
                # We calculate the absolute difference between the new drawing and the old one
                difference = np.sum(np.abs(mnist_image.astype(int) - last_submission.astype(int)))
                
                # Increased threshold to 15000 (requires a significantly different shape to pass)
                if difference < 15000: 
                    results.append(ValidationResult(
                        passed=False,
                        severity="error",
                        message="This drawing is too similar to your last one. Please draw the next digit fresh!"
                    ))

        # 3. BORDER CHECK: Warn if the drawing touches the edges of the canvas
        if raw_canvas is not None and len(raw_canvas.shape) == 3:
            # Look at the actual drawn strokes to see if they hit the edge
            alpha_channel = raw_canvas[:, :, 3]
            
            touches_top = np.sum(alpha_channel[0, :]) > 0
            touches_bottom = np.sum(alpha_channel[-1, :]) > 0
            touches_left = np.sum(alpha_channel[:, 0]) > 0
            touches_right = np.sum(alpha_channel[:, -1]) > 0
            
            if touches_top or touches_bottom or touches_left or touches_right:
                results.append(ValidationResult(
                    passed=False,
                    severity="warning",
                    message="Digit touches canvas border. Draw smaller."
                ))

        return results