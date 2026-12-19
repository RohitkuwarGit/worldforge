from aiortc import VideoStreamTrack
from av import VideoFrame

class WorldVideoTrack(VideoStreamTrack):
    def __init__(self, simulator):
        super().__init__()
        self.simulator = simulator

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = self.simulator.render()
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame
