"""Train the historical deadline bootstrap control on revised dynamics with the capped reward.

Takes the same arguments as run.py. This control is for comparing deadline handling
under the original delta-potential reward (the comparison uses --phi-cap 0).
"""
import run


class HistoricalDeadline(run.SoaringEnv):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if info['outcome'] == 'timeout':
            return obs, reward, False, True, info
        return obs, reward, terminated, truncated, info


if __name__ == '__main__':
    run.SoaringEnv = HistoricalDeadline
    run.main()
