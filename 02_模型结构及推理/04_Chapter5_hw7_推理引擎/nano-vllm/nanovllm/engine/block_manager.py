from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:
    """
    物理显存块（Block）。

    在 PagedAttention 中，序列的 token 会被切分成固定大小（block_size）的块，
    每个 Block 对应 KV Cache 中一段连续的显存，用来存放这些 token 的 key/value。
    Block 支持被多个序列共享（前缀缓存），因此使用引用计数管理生命周期。
    """

    def __init__(self, block_id):
        self.block_id = block_id          # 该块在 BlockManager 中的唯一编号（物理索引）
        self.ref_count = 0                # 引用计数：有多少序列正在使用该块；0 表示空闲
        self.hash = -1                    # 该块内容的哈希值；-1 表示尚未计算 / 无效
        self.token_ids = []               # 该块当前存储的 token 列表（用于哈希校验与缓存比对）

    def update(self, hash: int, token_ids: list[int]):
        """
        当块被填满 token 后，用其内容的哈希值和 token 列表更新块信息，
        这样该块就能被前缀缓存命中复用。
        """
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        """
        重置块状态，准备重新使用（引用计数置为 1 表示刚被占用）。
        hash 恢复为 -1、清空 token_ids，避免旧的缓存信息残留。
        """
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:
    """
    分块显存管理器（PagedAttention 的核心组件）。

    职责：
      1. 管理所有物理 Block 的分配与回收（free / used 两个集合）；
      2. 通过前缀哈希（prefix caching）实现 KV Cache 的跨序列复用；
      3. 用引用计数支持多个序列共享同一物理块。

    关键数据结构：
      - blocks:           所有物理块对象（下标即 block_id）
      - hash_to_block_id: 哈希值 -> 块编号 的映射，用于前缀缓存查找
      - free_block_ids:   空闲块编号的双端队列（从头部取用、尾部归还）
      - used_block_ids:   正在被使用的块编号集合
    """

    def __init__(
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
