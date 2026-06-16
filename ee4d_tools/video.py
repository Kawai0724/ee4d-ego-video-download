import av


class SequentialVideoReader:
    def __init__(self, video_path):
        self.video_path = str(video_path)
        self.container = av.open(self.video_path)
        self.current_frame_index = 0

    def get_frame(self, frame_idx):
        if frame_idx < self.current_frame_index:
            raise ValueError("frame_idx must be greater than or equal to the current frame index")
        for frame in self.container.decode(video=0):
            if self.current_frame_index == frame_idx:
                image = frame.to_image()
                self.current_frame_index += 1
                return image
            self.current_frame_index += 1
        raise ValueError(f"Reached end of video without finding frame {frame_idx}")

    def close(self):
        if self.container is not None:
            self.container.close()
            self.container = None

    def __del__(self):
        self.close()

