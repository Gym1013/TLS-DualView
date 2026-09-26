# TLS vocab files

These files follow the BERT `vocab.txt` convention: one token per line, and the
zero-based line number is the token id.

- `record_length_vocab.txt`: `[PAD]`, TLS record length tokens `1..18433`,
  `[CLS]`, `[MASK]`.
- `record_direction_vocab.txt`: direction labels `0`, `1`, then `[CLS]`,
  `[PAD]`, `[MASK]`.
- `handshake_byte_vocab.txt`: byte tokens `0..255`, then
  `[CLIENT_SERVER_SEP]`, `[TCP_OPTION_SEP]`, `[TCP_TLS_SEP]`, `[MASK]`,
  `[PAD]`. Data processing keeps TCP options and handshake sequences unpadded;
  `[PAD]` is reserved for model input collators.
