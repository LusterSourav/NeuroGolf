"""Build submission.zip from local rogermt7167 ONNX model files."""
import zipfile
import os

model_dir = '/Users/morningstar/Documents/The 2026 NeuroGolf Championship/pre-solved/rogermt7167'
output = '/Users/morningstar/Documents/The 2026 NeuroGolf Championship/submission_rogermt7167.zip'

with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(os.listdir(model_dir)):
        if fname.startswith('task') and fname.endswith('.onnx'):
            path = os.path.join(model_dir, fname)
            zf.write(path, fname)

size = os.path.getsize(output)
print(f'Created {output}')
print(f'Size: {size:,} bytes ({size/1024/1024:.2f} MB)')
