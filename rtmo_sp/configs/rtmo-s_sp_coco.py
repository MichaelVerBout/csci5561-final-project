# Fine-tune RTMO-s (body7 weights) for single-person, desk-style images.
#
# Run from the repository root:
#   PYTHONPATH=. python third_party/mmpose/tools/train.py \
#       rtmo_sp/configs/rtmo-s_sp_coco.py --work-dir work_dirs/rtmo-s_sp_416 --amp
#
# Environment overrides (defaults in brackets):
#   RTMO_SP_DATA [data/]  RTMO_SP_SIZE [416]  RTMO_SP_EPOCHS [30]
#   RTMO_SP_BATCH [32]    RTMO_SP_WORKERS [4] RTMO_SP_LR [0.0001]
#   RTMO_SP_DESKCROP [0.5]

_base_ = ['../../third_party/mmpose/configs/_base_/default_runtime.py']

custom_imports = dict(imports=['rtmo_sp.transforms'],
                      allow_failed_imports=False)

input_size_px = {{'$RTMO_SP_SIZE:416'}}
max_epochs = {{'$RTMO_SP_EPOCHS:30'}}
batch_size = {{'$RTMO_SP_BATCH:32'}}
num_workers = {{'$RTMO_SP_WORKERS:4'}}
base_lr = {{'$RTMO_SP_LR:0.0001'}}
desk_crop_prob = {{'$RTMO_SP_DESKCROP:0.5'}}
data_root = '{{$RTMO_SP_DATA:data/}}'

input_size = (input_size_px, input_size_px)
metafile = 'third_party/mmpose/configs/_base_/datasets/coco.py'

load_from = ('https://download.openmmlab.com/mmpose/v1/projects/rtmo/'
             'rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.pth')

# runtime
train_cfg = dict(by_epoch=True, max_epochs=max_epochs, val_interval=5)
val_cfg = dict()
test_cfg = dict()

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        max_keep_ckpts=2,
        save_best='coco/AP',
        rule='greater'))

optim_wrapper = dict(
    type='OptimWrapper',
    constructor='ForceDefaultOptimWrapperConstructor',
    optimizer=dict(type='AdamW', lr=base_lr, weight_decay=0.05),
    paramwise_cfg=dict(
        norm_decay_mult=0,
        bias_decay_mult=0,
        bypass_duplicate=True,
        force_default_settings=True,
        custom_keys=dict({'neck.encoder': dict(lr_mult=0.05)})),
    clip_grad=dict(max_norm=0.1, norm_type=2))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0,
         end=300),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=0,
        T_max=max_epochs,
        end=max_epochs,
        by_epoch=True,
        convert_to_iter_based=True),
]

# data
codec = dict(type='YOLOXPoseAnnotationProcessor', input_size=input_size)

# No Mosaic / MixUp: both paste several images together and produce
# multi-person scenes, which is the opposite of what we fine-tune for.
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='DeskCrop', prob=desk_crop_prob),
    dict(
        type='BottomupRandomAffine',
        input_size=input_size,
        shift_factor=0.1,
        shift_prob=0.5,
        scale_factor=(0.75, 1.25),
        scale_prob=0.5,
        scale_type='long',
        rotate_factor=10,
        rotate_prob=0.5,
        pad_val=(114, 114, 114),
        distribution='uniform',
        bbox_keep_corner=False,
        clip_border=True),
    dict(type='YOLOXHSVRandomAug'),
    dict(type='RandomFlip'),
    dict(type='FilterAnnotations', by_kpt=True, by_box=True,
         keep_empty=False),
    dict(type='GenerateTarget', encoder=codec),
    dict(type='PackPoseInputs'),
]

val_pipeline = [
    dict(type='LoadImage'),
    dict(
        type='BottomupResize', input_size=input_size, pad_val=(114, 114, 114)),
    dict(
        type='PackPoseInputs',
        meta_keys=('id', 'img_id', 'img_path', 'ori_shape', 'img_shape',
                   'input_size', 'input_center', 'input_scale'))
]

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=num_workers > 0,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CocoDataset',
        metainfo=dict(from_file=metafile),
        data_root=data_root,
        data_mode='bottomup',
        ann_file='coco/annotations/sp_train2017.json',
        data_prefix=dict(img='coco/train2017/'),
        pipeline=train_pipeline,
    ))

val_dataloader = dict(
    batch_size=1,
    num_workers=min(num_workers, 2),
    persistent_workers=num_workers > 0,
    pin_memory=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
    dataset=dict(
        type='CocoDataset',
        metainfo=dict(from_file=metafile),
        data_root=data_root,
        data_mode='bottomup',
        ann_file='coco/annotations/sp_val2017.json',
        data_prefix=dict(img='coco/val2017/'),
        test_mode=True,
        pipeline=val_pipeline,
    ))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'coco/annotations/sp_val2017.json',
    score_mode='bbox',
    nms_mode='none',
)
test_evaluator = val_evaluator

custom_hooks = [
    dict(type='SyncNormHook', priority=48),
    dict(
        type='EMAHook',
        ema_type='ExpMomentumEMA',
        momentum=0.0002,
        update_buffers=True,
        strict_load=False,
        priority=49),
]

# model: identical to RTMO-s except where noted
widen_factor = 0.5
deepen_factor = 0.33

model = dict(
    type='BottomupPoseEstimator',
    data_preprocessor=dict(
        type='PoseDataPreprocessor',
        pad_size_divisor=32,
        mean=[0, 0, 0],
        std=[1, 1, 1],
        batch_augments=[
            dict(
                type='BatchSyncRandomResize',
                # the original trains at 480-800 around 640; keep the same
                # +-25% range around the new input size
                random_size_range=(int(input_size_px * 0.75) // 32 * 32,
                                   int(input_size_px * 1.25) // 32 * 32),
                size_divisor=32,
                interval=1),
        ]),
    backbone=dict(
        type='CSPDarknet',
        deepen_factor=deepen_factor,
        widen_factor=widen_factor,
        out_indices=(2, 3, 4),
        spp_kernal_sizes=(5, 9, 13),
        norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg=dict(type='Swish'),
        init_cfg=None),
    neck=dict(
        type='HybridEncoder',
        in_channels=[128, 256, 512],
        deepen_factor=deepen_factor,
        widen_factor=widen_factor,
        hidden_dim=256,
        output_indices=[1, 2],
        encoder_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8, dropout=0.0),
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=1024,
                ffn_drop=0.0,
                act_cfg=dict(type='GELU'))),
        projector=dict(
            type='ChannelMapper',
            in_channels=[256, 256],
            kernel_size=1,
            out_channels=256,
            act_cfg=None,
            norm_cfg=dict(type='BN'),
            num_outs=2)),
    head=dict(
        type='RTMOHead',
        num_keypoints=17,
        featmap_strides=(16, 32),
        # The released weights finished in RTMO's second training stage
        # (RTMOModeSwitchHook at epoch 280); start fine-tuning in that mode.
        proxy_target_cc=True,
        head_module_cfg=dict(
            num_classes=1,
            in_channels=256,
            cls_feat_channels=256,
            channels_per_group=36,
            pose_vec_channels=256,
            widen_factor=widen_factor,
            stacked_convs=2,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='Swish')),
        assigner=dict(
            type='SimOTAAssigner',
            dynamic_k_indicator='oks',
            oks_calculator=dict(type='PoseOKS', metainfo=metafile),
            use_keypoints_for_center=True),
        prior_generator=dict(
            type='MlvlPointGenerator',
            centralize_points=True,
            strides=[16, 32]),
        dcc_cfg=dict(
            in_channels=256,
            feat_channels=128,
            num_bins=(192, 256),
            spe_channels=128,
            gau_cfg=dict(
                s=128,
                expansion_factor=2,
                dropout_rate=0.0,
                drop_path=0.0,
                act_fn='SiLU',
                pos_enc='add')),
        overlaps_power=0.5,
        loss_cls=dict(
            type='VariFocalLoss',
            reduction='sum',
            use_target_weight=True,
            loss_weight=1.0),
        loss_bbox=dict(
            type='IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0),
        loss_oks=dict(
            type='OKSLoss',
            reduction='none',
            metainfo=metafile,
            loss_weight=10.0),
        loss_vis=dict(
            type='BCELoss',
            use_target_weight=True,
            reduction='mean',
            loss_weight=1.0),
        loss_mle=dict(
            type='MLECCLoss',
            use_target_weight=True,
            loss_weight=5.0,
        ),
        loss_bbox_aux=dict(type='L1Loss', reduction='sum', loss_weight=1.0),
    ),
    test_cfg=dict(
        input_size=input_size,
        score_thr=0.1,
        nms_thr=0.65,
    ))
