import torch
from .models import ABCSeg


def load_model(path,device='cpu'):
    # Use checkpoints produced by this project; training states include RNG pickle.
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('architecture')!='abcseg':raise ValueError('Not an ABCSeg checkpoint')
    model=ABCSeg(width=state['config']['width'],deploy=state.get('deploy',False),b_type=state['config'].get('b_type','channel'),topology=state['config'].get('topology','legacy'))
    model.load_state_dict(state['model'],strict=True)
    return model.to(device).eval(),state
