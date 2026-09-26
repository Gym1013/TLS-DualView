"""TLS data processing and feature extraction tools.

Core helper modules:
- `capture_reader`: low-level PCAP/PCAPNG frame and packet reading.
- `handshake_sequence`: TCP segment parsing plus TCP options and TLS handshake tokenization.
- `tls_record_features`: TCP stream reassembly and TLS record sequence parsing.
- `rolling_session`: rolling session objects, JSONL writer, and rolling NPY saving.
- `dataset_io`: structured dataset filesystem helpers.
- `post_training_npz`: supervised post-training NPZ writing helpers.

Command modules:
- `split_labeled_dataset`: example class-directory train/val/test splitter.
- `extract_record_features`: labeled pcap -> train/val/test NPZ for post-training.
- `build_rolling_flow_dataset`: time-sharded pcaps -> rolling JSONL/NPY without intermediate pcaps.
- `filter_tls_pcaps`: keep only captures that contain TLS/DTLS records.
"""
