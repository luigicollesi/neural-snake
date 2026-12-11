"""Shared PPO rollout utilities for qualification and independent self-play."""
BUFFER_FIELDS = ("observations", "actions", "rewards", "returns",
                 "episode_starts", "values", "log_probs", "advantages")


def compact_rollout(buffer):
    """Keep only real transitions, without retaining the unused allocation."""
    used = buffer.buffer_size if buffer.full else buffer.pos
    if used < 1:
        raise ValueError("Cannot train on an empty rollout")
    if used < buffer.buffer_size:
        for key in BUFFER_FIELDS:
            setattr(buffer,key,getattr(buffer,key)[:used].copy())
    buffer.buffer_size = buffer.pos = used
    buffer.full = True
    return used


def minibatch_size(configured, used):
    if configured < 1 or used < 1:
        raise ValueError("Batch sizes must be positive")
    size = min(configured, used)
    # Avoid a singleton remainder when a larger alternative exists.
    # SB3 skips normalization for unavoidable singleton minibatches.
    while size > 2 and used % size == 1:
        size -= 1
    return size


def optimize_rollout(model, max_epochs=None):
    """Consume a prepared buffer using temporary PPO batch settings."""
    buffer = model.rollout_buffer
    if buffer is None or not buffer.full or buffer.buffer_size < 1:
        raise ValueError("A complete rollout is required")
    original_batch, original_epochs = model.batch_size, model.n_epochs
    size = minibatch_size(original_batch,buffer.buffer_size)
    model._current_progress_remaining = 1.0
    try:
        model.batch_size = size
        if max_epochs is not None:
            model.n_epochs = min(original_epochs,max_epochs)
        model.train()
    finally:
        model.batch_size, model.n_epochs = original_batch, original_epochs
    return size
