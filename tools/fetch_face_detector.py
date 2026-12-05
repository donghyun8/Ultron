"""Download the OpenCV SSD face detector and verify its exact SHA-256."""
import hashlib
from pathlib import Path
import urllib.request

URL = ('https://raw.githubusercontent.com/opencv/opencv_3rdparty/'
       'dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel')
SHA256 = '2a56a11a57a4a295956b0660b4a3d76bbdca2206c4961cea8efe7d95c7cb2f2d'
TARGET = Path(__file__).resolve().parents[1] / 'edge/models/res10_300x300_ssd_iter_140000.caffemodel'

def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print('Face detector already verified.')
        return
    temporary = TARGET.with_suffix('.download')
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open('wb') as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Face detector SHA-256 mismatch; destination was not changed.')
        temporary.replace(TARGET)
    finally:
        if temporary.exists():
            temporary.unlink()
    print('Downloaded and verified:', TARGET.name)

if __name__ == '__main__':
    main()
