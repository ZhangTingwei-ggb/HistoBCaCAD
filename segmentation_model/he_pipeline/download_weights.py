"""Download and verify the public HistoBCaCAD segmentation checkpoint."""
import urllib.request

from .common import resolve, save_json, sha256

URL = 'https://huggingface.co/yuxinwu/histobcacad/resolve/main/bcaseg_latest.pth'
SHA256 = '9ca9c8c4a8f3a629fac5a0d10b129b5a4256085700d4d548744f19d7f9f7e493'
SIZE = 2491867476


def main():
    destination = resolve('checkpoints/bcaseg_latest.pth')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != SIZE or sha256(destination) != SHA256:
            raise RuntimeError('Existing checkpoint differs from the public checksum; preserve and inspect it')
    else:
        temporary = destination.with_suffix('.pth.part')
        count = 0
        with urllib.request.urlopen(URL, timeout=60) as source, temporary.open('wb') as output:
            while block := source.read(8 * 1024 * 1024):
                output.write(block)
                count += len(block)
                if count % (256 * 1024 * 1024) == 0:
                    print(f'Downloaded {count / 1e9:.2f}/{SIZE / 1e9:.2f} GB', flush=True)
        if temporary.stat().st_size != SIZE or sha256(temporary) != SHA256:
            raise RuntimeError('Downloaded checkpoint checksum failed')
        temporary.replace(destination)
    save_json(destination.with_suffix('.source.json'), {'url': URL, 'sha256': SHA256, 'bytes': SIZE})
    print(f'Author checkpoint verified: {destination}', flush=True)


if __name__ == '__main__':
    main()
