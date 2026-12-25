"""
文件名称：Algorithm/TemporalFilter.py
文件作用：消除瞬时视觉信号抖动
主要输入：信号有效性、单调时间和间隔阈值
主要输出：稳定确认状态
依赖模块：Python 标准库
在整个项目中的位置：时序算法
"""
class StableSignal:
    def __init__(self, seconds, frames, max_gap):
        self.seconds = seconds
        self.frames = frames
        self.max_gap = max_gap
        self.reset()

    def reset(self):
        self.since = self.last = None
        self.count = 0

    def update(self, valid, now):
        """无证据、间隔过长或时间倒退时重新累计。"""
        if not valid:
            self.reset()
            return False
        if self.last is None or now <= self.last or now - self.last > self.max_gap:
            self.reset()
            self.since = now
        self.last = now
        self.count += 1
        return self.count >= self.frames and now - self.since >= self.seconds
