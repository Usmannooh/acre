import torch


def build_optimizer(args, model):

    ve_params = list(model.visual_extractor.parameters())
    llm_params = model.llm_parameters()            # [] when --decoder base
    taken = set(map(id, ve_params)) | set(map(id, llm_params))
    ed_params = [p for p in model.parameters() if id(p) not in taken]

    groups = [{'params': ve_params, 'lr': args.lr_ve},
              {'params': ed_params, 'lr': args.lr_ed}]
    if llm_params:
        groups.append({'params': llm_params, 'lr': args.lr_llm})
    if getattr(model, 'freeze_base', False):
        for g in groups:
            g['params'] = [p for p in g['params'] if p.requires_grad]
        groups = [g for g in groups if g['params']]

    optimizer = getattr(torch.optim, args.optim)(
        groups,
        betas=tuple(args.adam_betas),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
        amsgrad=args.amsgrad,
    )
    return optimizer


def build_lr_scheduler(args, optimizer):
    return getattr(torch.optim.lr_scheduler, args.lr_scheduler)(optimizer, args.step_size, args.gamma)
