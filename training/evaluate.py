"""Menguji model yang sudah dilatih di data uji, tanpa training ulang.

Dipakai bila training terhenti tetapi bobot terbaiknya sudah tersimpan.
Cara pakai:  python evaluate.py <nama> <best.pt> <bobot_awal> <dataset.yaml> <augmentasi> <epoch> <menit>
"""
import sys

from train import test_and_log

if __name__ == "__main__":
    test_and_log(*sys.argv[1:])
