# Architecture
Browser React app creates a peer connection and posts its SDP offer to FastAPI `/offer`.
The backend returns an SDP answer, sends video on a WebRTC media track, and receives actions on a DataChannel.
