"""One lock for heavy neural inference (PyTorch speaker-ID, Whisper, Piper).

With full duplex these run on different threads at once. Each library is fine alone, but several native runtimes
(OpenMP in PyTorch, CTranslate2, ONNX Runtime) hitting the allocator concurrently is what crashed the process on
macOS. Serialising them costs a few hundred ms in the worst case and removes that class of crash. The per-frame
voice-activity check is tiny and is not locked, so interruption stays instant."""
import threading

ML_LOCK = threading.RLock()
