"""Bounded explicit discovery intent, derived only from train-observed genre vectors."""
from copy import copy
from dataclasses import asdict, dataclass
import math

import torch

from .content import EPS
from .domain import DataError, GENRES


@dataclass(frozen=True)
class DiscoveryIntent:
    genre: str | None = None
    strength: float = .25

    def __post_init__(self):
        if self.genre is not None and self.genre not in GENRES[1:]:
            raise DataError('Choose a recognized discovery genre, excluding unknown')
        if (type(self.strength) not in (int,float) or not math.isfinite(self.strength)
                or not 0 <= self.strength <= .5):
            raise DataError('Discovery influence must be finite between 0 and 0.5')


@torch.inference_mode()
def condition_content(content, user_id, intent: DiscoveryIntent):
    """Return a shallow model view and a new profile tensor; never alter trained resources."""
    trace={'intent':asdict(intent),'applied':False,'reason':'no_active_intent',
           'policy':'blend unit historical profile and unit train-only genre centroid; cap influence at 0.5',
           'psychological_mood_inferred':False}
    if intent.genre is None or intent.strength == 0:
        return content,trace
    reason=content.fallback_reason(user_id)
    if reason:
        trace['reason']='historical_profile_unavailable: '+reason
        return content,trace
    indices=[content.item_index[i] for i in content.item_ids if intent.genre in content.movies[i].genres]
    trace['prototype_training_items']=len(indices)
    if not indices:
        trace['reason']='no_train_observed_items_with_discovery_genre'
        return content,trace
    prototype=content.vectors[indices].mean(dim=0)
    profile=content.profiles[user_id]
    if prototype.norm().item()<=EPS:
        trace['reason']='zero_norm_genre_centroid'
        return content,trace
    conditioned=(1-intent.strength)*profile/profile.norm()+intent.strength*prototype/prototype.norm()
    if conditioned.norm().item()<=EPS:
        trace['reason']='zero_norm_conditioned_profile'
        return content,trace
    view=copy(content)
    view.profiles=dict(content.profiles)
    view.profiles[user_id]=conditioned
    view.explanation='Cosine similarity to historical preferences blended with explicit discovery intent'
    trace.update({'applied':True,'reason':'explicit_discovery_intent',
                  'profile_dimensions':len(conditioned)})
    view.discovery_trace=trace
    return view,trace
