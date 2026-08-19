from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import time
import torch
from progress.bar import Bar
from object_det.models.data_parallel import DataParallel
from object_det.utils.utils import AverageMeter
from tqdm import tqdm

class ModelWithLoss(torch.nn.Module):
  def __init__(self, model, loss):
    super(ModelWithLoss, self).__init__()
    self.model = model
    self.loss = loss
  
  def forward(self, batch):
    outputs = self.model(batch['input'])  #batch['input']是torch.Size([2, 3, 960, 1280])  self.model是git-apa-perception-mono3dod-t2/mono3DOD_Parking/mono3DOD_Parking_code/src/object_det/models/networks/msra_resnet.py
    loss, loss_stats = self.loss(outputs, batch)
    return outputs[-1], loss, loss_stats

class BaseTrainer(object):
  def __init__(
    self, opt, model, optimizer=None):
    self.opt = opt
    self.optimizer = optimizer
    self.loss_stats, self.loss = self._get_losses(opt)
    self.model_with_loss = ModelWithLoss(model, self.loss)

  def set_device(self, gpus, chunk_sizes, device):
    if len(gpus) > 1:
      self.model_with_loss = DataParallel(
        self.model_with_loss, device_ids=gpus, 
        chunk_sizes=chunk_sizes).to(device)
    else:
      self.model_with_loss = self.model_with_loss.to(device)
    
    for state in self.optimizer.state.values():
      for k, v in state.items():
        if isinstance(v, torch.Tensor):
          state[k] = v.to(device=device, non_blocking=True)

  def run_epoch(self, phase, epoch, data_loader):
    model_with_loss = self.model_with_loss
    if phase == 'train':
      model_with_loss.train()
    else:
      if len(self.opt.gpus) > 1:
        model_with_loss = self.model_with_loss.module
      model_with_loss.eval()
      torch.cuda.empty_cache()

    opt = self.opt
    results = {}
    data_time, net_time = AverageMeter(), AverageMeter()
    step_time = AverageMeter()
    avg_loss_stats = {l: AverageMeter() for l in self.loss_stats}
    num_iters = len(data_loader) if opt.num_iters < 0 else opt.num_iters
    bar = Bar('{}/{}'.format(opt.task, opt.exp_id), max=num_iters)
    end = time.time()
    processed_samples = 0
    # for iter_id, batch in enumerate(data_loader):
    for iter_id, batch in enumerate(tqdm(data_loader, desc=f"Epoch {epoch}")):  #0307 显示时间
      if iter_id >= num_iters:
        break
      data_time.update(time.time() - end)
      net_start = time.time()

      for k in batch:
        if k != 'meta':
          batch[k] = batch[k].to(device=opt.device, non_blocking=True)    
      output, loss, loss_stats = model_with_loss(batch)
      batch_size = batch['input'].size(0)
      loss = loss.mean()
      if phase == 'train':
        # self.optimizer.zero_grad()
        self.optimizer.zero_grad(set_to_none=True)  #0305
        loss.backward()
        self.optimizer.step()
      loss_values = {}
      for l in avg_loss_stats:
        loss_values[l] = loss_stats[l].mean().item()
        avg_loss_stats[l].update(loss_values[l], batch_size)

      net_time.update(time.time() - net_start)
      step_time.update(data_time.val + net_time.val)
      processed_samples += batch_size
      current_img_per_sec = batch_size / max(step_time.val, 1e-12)
      avg_img_per_sec = processed_samples / max(step_time.sum, 1e-12)

      Bar.suffix = '{phase}: [{0}][{1}/{2}]|Tot: {total:} |ETA: {eta:} '.format(
        epoch, iter_id, num_iters, phase=phase,
        total=bar.elapsed_td, eta=bar.eta_td)
      for l in avg_loss_stats:
        Bar.suffix = Bar.suffix + '|{} {:.4f} '.format(l, avg_loss_stats[l].avg)
      if not opt.hide_data_time:
        Bar.suffix = Bar.suffix + \
          '|Step {st.val:.3f}s({st.avg:.3f}s) ' \
          '|Data {dt.val:.3f}s({dt.avg:.3f}s) ' \
          '|Net {nt.val:.3f}s({nt.avg:.3f}s) ' \
          '|img/s {ips:.2f}({avg_ips:.2f})'.format(
            st=step_time, dt=data_time, nt=net_time,
            ips=current_img_per_sec, avg_ips=avg_img_per_sec)
      if opt.print_iter > 0:
        if iter_id % opt.print_iter == 0:
          print('{}/{}| {}'.format(opt.task, opt.exp_id, Bar.suffix)) 
      else:
        bar.next()
      
      if opt.debug > 0:
        self.debug(batch, output, iter_id)
      
      if opt.test:
        self.save_result(output, batch, results)
      del output, loss, loss_stats
      end = time.time()
    
    bar.finish()
    ret = {k: v.avg for k, v in avg_loss_stats.items()}
    ret['time'] = bar.elapsed_td.total_seconds() / 60.
    return ret, results
  
  def debug(self, batch, output, iter_id):
    raise NotImplementedError

  def save_result(self, output, batch, results):
    raise NotImplementedError

  def _get_losses(self, opt):
    raise NotImplementedError
  
  def val(self, epoch, data_loader):
    return self.run_epoch('val', epoch, data_loader)

  def train(self, epoch, data_loader):
    return self.run_epoch('train', epoch, data_loader)





#下面是原先的
# from __future__ import absolute_import
# from __future__ import division
# from __future__ import print_function

# import time
# import torch
# from progress.bar import Bar
# from object_det.models.data_parallel import DataParallel
# from object_det.utils.utils import AverageMeter
# from tqdm import tqdm

# class ModelWithLoss(torch.nn.Module):
#   def __init__(self, model, loss):
#     super(ModelWithLoss, self).__init__()
#     self.model = model
#     self.loss = loss
  
#   def forward(self, batch):
#     outputs = self.model(batch['input'])  #batch['input']是torch.Size([2, 3, 960, 1280])  self.model是git-apa-perception-mono3dod-t2/mono3DOD_Parking/mono3DOD_Parking_code/src/object_det/models/networks/msra_resnet.py
#     loss, loss_stats = self.loss(outputs, batch)
#     return outputs[-1], loss, loss_stats

# class BaseTrainer(object):
#   def __init__(
#     self, opt, model, optimizer=None):
#     self.opt = opt
#     self.optimizer = optimizer
#     self.loss_stats, self.loss = self._get_losses(opt)
#     self.model_with_loss = ModelWithLoss(model, self.loss)

#   def set_device(self, gpus, chunk_sizes, device):
#     if len(gpus) > 1:
#       self.model_with_loss = DataParallel(
#         self.model_with_loss, device_ids=gpus, 
#         chunk_sizes=chunk_sizes).to(device)
#     else:
#       self.model_with_loss = self.model_with_loss.to(device)
    
#     for state in self.optimizer.state.values():
#       for k, v in state.items():
#         if isinstance(v, torch.Tensor):
#           state[k] = v.to(device=device, non_blocking=True)

#   def run_epoch(self, phase, epoch, data_loader):
#     model_with_loss = self.model_with_loss
#     if phase == 'train':
#       model_with_loss.train()
#     else:
#       if len(self.opt.gpus) > 1:
#         model_with_loss = self.model_with_loss.module
#       model_with_loss.eval()
#       torch.cuda.empty_cache()

#     opt = self.opt
#     results = {}
#     data_time, batch_time = AverageMeter(), AverageMeter()
#     avg_loss_stats = {l: AverageMeter() for l in self.loss_stats}
#     num_iters = len(data_loader) if opt.num_iters < 0 else opt.num_iters
#     bar = Bar('{}/{}'.format(opt.task, opt.exp_id), max=num_iters)
#     end = time.time()
#     # for iter_id, batch in enumerate(data_loader):
#     for iter_id, batch in enumerate(tqdm(data_loader, desc=f"Epoch {epoch}")):  #0307 显示时间
#       if iter_id >= num_iters:
#         break
#       data_time.update(time.time() - end)

#       for k in batch:
#         if k != 'meta':
#           batch[k] = batch[k].to(device=opt.device, non_blocking=True)    
#       output, loss, loss_stats = model_with_loss(batch)
#       loss = loss.mean()
#       if phase == 'train':
#         # self.optimizer.zero_grad()
#         self.optimizer.zero_grad(set_to_none=True)  #0305
#         loss.backward()
#         self.optimizer.step()
#       batch_time.update(time.time() - end)
#       end = time.time()

#       Bar.suffix = '{phase}: [{0}][{1}/{2}]|Tot: {total:} |ETA: {eta:} '.format(
#         epoch, iter_id, num_iters, phase=phase,
#         total=bar.elapsed_td, eta=bar.eta_td)
#       for l in avg_loss_stats:
#         avg_loss_stats[l].update(
#           loss_stats[l].mean().item(), batch['input'].size(0))
#         Bar.suffix = Bar.suffix + '|{} {:.4f} '.format(l, avg_loss_stats[l].avg)
#       if not opt.hide_data_time:
#         Bar.suffix = Bar.suffix + '|Data {dt.val:.3f}s({dt.avg:.3f}s) ' \
#           '|Net {bt.avg:.3f}s'.format(dt=data_time, bt=batch_time)
#       if opt.print_iter > 0:
#         if iter_id % opt.print_iter == 0:
#           print('{}/{}| {}'.format(opt.task, opt.exp_id, Bar.suffix)) 
#       else:
#         bar.next()
      
#       if opt.debug > 0:
#         self.debug(batch, output, iter_id)
      
#       if opt.test:
#         self.save_result(output, batch, results)
#       del output, loss, loss_stats
    
#     bar.finish()
#     ret = {k: v.avg for k, v in avg_loss_stats.items()}
#     ret['time'] = bar.elapsed_td.total_seconds() / 60.
#     return ret, results
  
#   def debug(self, batch, output, iter_id):
#     raise NotImplementedError

#   def save_result(self, output, batch, results):
#     raise NotImplementedError

#   def _get_losses(self, opt):
#     raise NotImplementedError
  
#   def val(self, epoch, data_loader):
#     return self.run_epoch('val', epoch, data_loader)

#   def train(self, epoch, data_loader):
#     return self.run_epoch('train', epoch, data_loader)