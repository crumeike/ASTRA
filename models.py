#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Model architecture definitions with dropout support for post-tornado damage recognition experiments.
"""

import torch
import torch.nn as nn
from torchvision import models
import os

# Autograd anomaly detection (debugging only; slows training). Enable with ASTRA_DETECT_ANOMALY=1.
if os.environ.get('ASTRA_DETECT_ANOMALY', '0') == '1':
    torch.autograd.set_detect_anomaly(True)


# Most recent checkpoint path returned by resolve_checkpoint.
LAST_RESOLVED_CHECKPOINT = None


def resolve_checkpoint(model_name, family, checkpoint_path=None):
    """
    Return the path of a fine-tuned checkpoint for 'zero-shot' mode.

    Uses ``checkpoint_path`` if given, otherwise
    ``$ASTRA_CHECKPOINT_DIR/<family>/<model_name>/checkpoints/best_model.pth``
    (default root: ``./checkpoints``). ``model_name`` is the run folder name,
    e.g. ``convnext_base_20250602_035851``.
    """
    if checkpoint_path:
        candidates = [checkpoint_path]
    else:
        root = os.environ.get('ASTRA_CHECKPOINT_DIR', 'checkpoints')
        candidates = [os.path.join(root, family, model_name, 'checkpoints', 'best_model.pth')]
    for candidate in candidates:
        if os.path.exists(candidate):
            global LAST_RESOLVED_CHECKPOINT
            LAST_RESOLVED_CHECKPOINT = candidate
            return candidate
    raise FileNotFoundError(
        f"Checkpoint not found for {model_name}. Tried: {candidates}. "
        f"Pass --checkpoint /path/to/best_model.pth or set ASTRA_CHECKPOINT_DIR."
    )

def replace_activation(model, model_variant_name, activation_class, activation_kwargs=None, verbose=True):
    """
    Replace all common activation functions in a model with a new activation type.
    Args:
        model (nn.Module): The model to modify.
        activation_class (type): The CLASS of the new activation (e.g., nn.LeakyReLU, not an instance).
        activation_kwargs (dict): Keyword arguments for the activation (e.g., {'negative_slope': 0.01}).
        verbose (bool): If True, print each replacement made.
    """
    if activation_kwargs is None:
        activation_kwargs = {}

    activation_classes = (
        nn.ReLU,
        nn.ReLU6,        # Used in MobileNet
        nn.LeakyReLU,
        nn.ELU,
        nn.SELU,
        nn.PReLU,
        nn.GELU,
        nn.SiLU,
        nn.Softplus,
        nn.Hardswish,    # Used in MobileNetV3
        nn.Hardsigmoid,  # Also used in MobileNetV3
        nn.Mish,         # Sometimes used in newer architectures
        nn.Tanh,
        nn.Sigmoid
    )

    replaced_count = 0
    count = 0
    if 'googlenet' in model_variant_name.lower() or 'inception' in model_variant_name.lower():
        import types

        functional_replaced = 0
        for name, module in model.named_modules():
            if module.__class__.__name__ == 'BasicConv2d':
                module.activation = activation_class(**activation_kwargs)

                def new_forward(self, x):
                    x = self.conv(x)
                    x = self.bn(x)
                    x = self.activation(x)
                    return x

                module.forward = types.MethodType(new_forward, module)
                functional_replaced += 1

        if verbose and functional_replaced > 0:
            print(f"[REPLACED] {functional_replaced} functional ReLU in BasicConv2d → {activation_class.__name__}")
        # replaced_count += functional_replaced

    for name, module in model.named_modules():
        if isinstance(module, activation_classes):
            parts = name.split('.')
            parent = model
            for p in parts[:-1]:  # Traverse to parent
                if p.isdigit():
                    parent = parent[int(p)]
                else:
                    parent = getattr(parent, p)

            # Create a NEW instance for each replacement
            new_activation = activation_class(**activation_kwargs)
            setattr(parent, parts[-1], new_activation)
            replaced_count += 1

            if verbose:
                print(f"[REPLACED ACTIVATION] {name}: {type(module).__name__} → {type(new_activation).__name__}")
            if count < 1:
                with open("replaced_activations_v2.txt", "a") as f:
                    f.write(f"="*50 + "\n")
                    f.write(f"Model: {model_variant_name}\n")  # ✅ Use the passed name
                    f.write(f"Activation function: {type(new_activation).__name__}\n")
                    f.write(f"[REPLACED ACTIVATION] {name}: {type(module).__name__} → {type(new_activation).__name__}\n")
                count += 1

    if verbose:
        print(f"\n✅ Total activations replaced: {replaced_count}")
        with open("replaced_activations_v2.txt", "a") as f:
            f.write(f"="*50 + "\n")
            f.write(f"Model: {model_variant_name}\n")  # ✅ Use the passed name
            f.write(f"New Activation function: {activation_class.__name__}\n")
            f.write(f"✅ Total activations replaced: {replaced_count}\n")

    return replaced_count

def get_activation_function(activation, allow_inplace=True):
    """
    Get activation function class and kwargs.

    Args:
        activation (str): Activation function name
        allow_inplace (bool): Whether to use inplace operations (set False for residual architectures)

    Returns:
        tuple: (activation_class, activation_kwargs)
    """
    activation = activation.lower()

    # Determine if inplace should be used
    use_inplace = allow_inplace

    if activation == 'relu':
        print("Using ReLU activation...")
        return nn.ReLU, {'inplace': use_inplace}
    elif activation == 'leakyrelu' or activation == 'leaky_relu':
        print("Using Leaky ReLU activation...")
        return nn.LeakyReLU, {'negative_slope': 0.01, 'inplace': use_inplace}
    elif activation == 'gelu':
        print("Using GELU activation...")
        return nn.GELU, {}
    elif activation == 'silu' or activation == 'swish':
        print("Using SiLU activation...")
        return nn.SiLU, {'inplace': use_inplace}
    elif activation == 'elu':
        print("Using ELU activation...")
        return nn.ELU, {'inplace': use_inplace}
    elif activation == 'prelu':
        print("Using PReLU activation...")
        return nn.PReLU, {}
    else:
        raise ValueError(f"Unsupported activation: {activation}")

def get_model_default_activation(model):
    """Detect the default activation function of a model."""
    activation_classes = (
        nn.ReLU,
        nn.ReLU6,        # Used in MobileNet
        nn.LeakyReLU,
        nn.ELU,
        nn.SELU,
        nn.PReLU,
        nn.GELU,
        nn.SiLU,
        nn.Softplus,
        nn.Hardswish,    # Used in MobileNetV3
        nn.Hardsigmoid,  # Also used in MobileNetV3
        nn.Mish,         # Sometimes used in newer architectures
        nn.Tanh,
        nn.Sigmoid
    )

    for name, module in model.named_modules():
        if isinstance(module, activation_classes):
            return type(module).__name__
    return "Unknown"

def apply_dropout(model, dropout_rate=0.0, dropout_type='standard', hidden_dim=256, verbose=True):
    """
    Apply dropout to specific layers in the model.

    Args:
        model (nn.Module): Neural network model
        dropout_rate (float): Dropout probability (0.0 to 1.0)
        dropout_type (str): Type of dropout ('standard', 'spatial', 'feature')
        hidden_dim (int): Size of new hidden layer (if inserted)
        verbose (bool): If True, prints where dropout is applied

    Returns:
        nn.Module: Modified model
    """
    # For models with a classifier attribute (like VGG, DenseNet, MobileNet, EfficientNet)
    if hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Sequential):
            layers = list(model.classifier.children())
            for i, layer in enumerate(layers):
                if isinstance(layer, nn.Linear) and i < len(layers) - 1:
                    layers.insert(i + 1, nn.Dropout(dropout_rate))
                    if verbose:
                        print(f"[DROPOUT] Inserted dropout after Linear layer in model.classifier at index {i}.")
                    break
            model.classifier = nn.Sequential(*layers)
        # For models with a single Linear layer in classifier
        elif isinstance(model.classifier, nn.Linear):
            # For simpler models with a single classifier layer
            fc_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(fc_features, model.classifier.out_features)
            )
            if verbose:
                print(f"[DROPOUT] Replaced model.classifier Linear with dropout layers.")

    # For ResNet models
    if hasattr(model, 'fc') and isinstance(model.fc, nn.Linear):
        fc_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fc_features, model.fc.out_features)
        )
        if verbose:
            print(f"[DROPOUT] Replaced model.fc Linear with dropout layers.")


    # For Vision Transformers
    if hasattr(model, 'heads') and hasattr(model.heads, 'head'):
        head_features = model.heads.head.in_features
        model.heads.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(head_features, model.heads.head.out_features)
        )
        if verbose:
            print(f"[DROPOUT] Modified Vision Transformer head with dropout layers.")

    # Spatial dropout for convolutional layers (if requested)
    if dropout_type in ['spatial', 'feature'] and hasattr(model, 'features'):
        # Apply dropout after certain convolutional blocks
        feature_modules = list(model.features.children())
        modified_features = []

        for i, module in enumerate(feature_modules):
            modified_features.append(module)

            # Add dropout after convolutional blocks (but not too frequently)
            if (i > 0 and i % 3 == 0 and i < len(feature_modules) - 1):
                if dropout_type == 'spatial':
                    # Spatial dropout (drops entire feature maps)
                    if hasattr(module, 'out_channels'):
                        modified_features.append(nn.Dropout2d(dropout_rate/2))  # Use lower rate for spatial
                        if verbose:
                            print(f"[DROPOUT] Applied Spatial Dropout2d after conv layer {i}.")
                elif dropout_type == 'feature':
                    # Feature dropout (drops individual features)
                    modified_features.append(nn.Dropout(dropout_rate/2))
                    if verbose:
                        print(f"[DROPOUT] Applied Feature Dropout after conv layer {i}.")
        model.features = nn.Sequential(*modified_features)

    return model

def disable_inplace_operations(model):
    """
    Recursively disable all inplace operations in a model.
    Critical for models with skip connections like MobileNet, ResNet, EfficientNet.
    """
    disabled_count = 0

    for name, module in model.named_modules():
        # Disable inplace in activation functions
        if hasattr(module, 'inplace'):
            if module.inplace:
                module.inplace = False
                disabled_count += 1
                print(f"[DISABLED INPLACE] {name}: {type(module).__name__}")

    print(f"✅ Disabled inplace in {disabled_count} modules")
    return disabled_count

def fix_mobilenet_inplace(model):
    """
    Fix MobileNet's InvertedResidual blocks to avoid inplace operations.
    """
    import types

    def new_inverted_residual_forward(self, x):
        """Modified forward that avoids inplace operations."""
        if self.use_res_connect:
            # Store identity BEFORE any operations
            identity = x.clone()  # ✅ Clone to avoid issues
            out = self.block(x)
            # Use non-inplace addition
            return out.add(identity)  # ✅ Non-inplace add
        else:
            return self.block(x)

    fixed_count = 0
    for name, module in model.named_modules():
        if module.__class__.__name__ == 'InvertedResidual':
            module.forward = types.MethodType(new_inverted_residual_forward, module)
            fixed_count += 1

    print(f"✅ Fixed {fixed_count} InvertedResidual blocks")
    return fixed_count


def create_model(model_name, num_classes, activation='relu', dropout_rate=0.0, dropout_type='standard', mode='train', places365_checkpoint=None, checkpoint_path=None):
    """
    Create a model with the specified architecture and dropout.

    Args:
        model_name (str): Model architecture name
        num_classes (int): Number of output classes
        activation (str): Activation function name
        dropout_rate (float): Dropout probability (0.0 to 1.0)
        dropout_type (str): Type of dropout ('standard', 'spatial', 'feature')
        mode (str): Mode of operation ('train' or 'zero-shot')
        places365_checkpoint (str): Path to Places365 .pth.tar file (optional)
        checkpoint_path (str): Fine-tuned checkpoint (best_model.pth) for 'zero-shot' mode (optional)

    Returns:
        nn.Module: Neural network model
    """

    # ✅ Architectures with skip connections that break with inplace operations
    no_inplace_models = [
        'mobilenet', 'efficientnet', 'regnet', 'resnet', 'resnext',
        'wide_resnet', 'densenet', 'shufflenet', 'mnasnet',
        'swin', 'vit', # Transformers also have skip connections
        'places365'  # ✅ Add places365 to no-inplace list
    ]

    # Check if current model needs inplace disabled
    allow_inplace = not any(arch in model_name.lower() for arch in no_inplace_models)

    # Get activation function CLASS and kwargs
    if activation == 'default':
        pass  # No replacement needed
        print("Using default activation...")
    else:
        act_class, act_kwargs = get_activation_function(activation, allow_inplace=allow_inplace)

        print(f"Using {activation} activation (inplace={'enabled' if allow_inplace else 'DISABLED'})...")

    # ============================================================
    # PLACES365 MODELS SECTION
    # ============================================================

    if model_name.endswith('_places365') or model_name.endswith('_hybrid1365'):
        """
        Places365 pre-trained models for scene recognition.
        Requires downloading .pth.tar files from:
        http://places2.csail.mit.edu/models_places365/

        Available models:
        - resnet18_places365, resnet50_places365
        - alexnet_places365
        - densenet161_places365

        Note: Only 4 PyTorch models are available from Places365.
        Other architectures (VGG, GoogLeNet, ResNet152) exist only as Caffe models.
        """

        # Extract architecture from model name
        if '_places365' in model_name:
            arch = model_name.replace('_places365', '')
            num_scene_classes = 365
        elif '_hybrid1365' in model_name:
            arch = model_name.replace('_hybrid1365', '')
            num_scene_classes = 1365  # Places365 + ImageNet

        # Validate architecture is available
        available_archs = ['resnet18', 'resnet50', 'alexnet', 'densenet161']
        if arch not in available_archs:
            raise ValueError(
                f"'{arch}' is not available as a PyTorch Places365 model. "
                f"Available: {available_archs}. "
                f"Other models (VGG, GoogLeNet, ResNet152) are only available as Caffe models."
            )

        print(f"Loading Places365 {arch.upper()} model ({num_scene_classes} scene classes)...")

        # Auto-detect checkpoint if not provided
        if places365_checkpoint is None:
            # Try to find in standard location
            default_checkpoint = os.path.join('pretrained_models', f"{arch}_places365.pth.tar")
            if os.path.exists(default_checkpoint):
                places365_checkpoint = default_checkpoint
                print(f"✅ Auto-detected checkpoint: {default_checkpoint}")
            else:
                raise ValueError(
                    f"places365_checkpoint path required for {model_name}.\n"
                    f"Expected location: {default_checkpoint}\n"
                    f"Download using: python -c \"from models import download_places365_model; "
                    f"download_places365_model('{arch}')\"\n"
                    f"Or download manually from: http://places2.csail.mit.edu/models_places365/"
                )

        if not os.path.exists(places365_checkpoint):
            raise FileNotFoundError(
                f"Places365 checkpoint not found: {places365_checkpoint}\n"
                f"Download using: python -c \"from models import download_places365_model; "
                f"download_places365_model('{arch}')\""
            )

        # Create base architecture
        if arch == 'resnet18':
            model = models.resnet18(num_classes=num_scene_classes)
        elif arch == 'resnet50':
            model = models.resnet50(num_classes=num_scene_classes)
        elif arch == 'alexnet':
            model = models.alexnet(num_classes=num_scene_classes)
        elif arch == 'densenet161':
            model = models.densenet161(num_classes=num_scene_classes)
        else:
            raise ValueError(f"Unsupported Places365 architecture: {arch}")

        # Load Places365 pre-trained weights
        print(f"Loading weights from {places365_checkpoint}...")

        # Load to CPU first for flexibility, then move to device later
        # This prevents CUDA errors and works on both CPU/GPU machines
        checkpoint = torch.load(places365_checkpoint, map_location='cpu')

        # Handle different checkpoint formats
        state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

        # Remove 'module.' prefix if present (from DataParallel)
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k.replace('module.', '')

            # Fix DenseNet naming: older checkpoints use 'norm.1' but PyTorch expects 'norm1'
            if arch == 'densenet161':
                name = name.replace('norm.1', 'norm1')
                name = name.replace('norm.2', 'norm2')
                name = name.replace('conv.1', 'conv1')
                name = name.replace('conv.2', 'conv2')

            new_state_dict[name] = v

        model.load_state_dict(new_state_dict)
        print("✅ Places365 weights loaded successfully")

        # Replace activation functions if requested
        if activation != 'default':
            print(f"Custom activation '{activation}' requested for {model_name}...")
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            original_activation = get_model_default_activation(model)
            print(f"\n✅ Original activation: {original_activation}")
            print(f"🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")
            print("="*50)

        # Adapt final layer for your task
        print(f"Adapting model from {num_scene_classes} classes → {num_classes} classes...")

        if arch in ['resnet18', 'resnet50']:
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif arch == 'alexnet':
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)
        elif arch == 'densenet161':
            model.classifier = nn.Linear(model.classifier.in_features, num_classes)

        print(f"✅ {model_name} ready for {num_classes}-class task")



    # ============================================================
    # STANDARD MODELS SECTION
    # ============================================================

    # ResNet family
    # elif model_name.startswith('resnet'):
    if model_name.startswith('resnet'):
        if model_name == 'resnet18' or model_name == 'resnet18_imagenet':
            print("Using ResNet18...")
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif model_name == 'resnet34':
            print("Using ResNet34...")
            model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        elif model_name == 'resnet50' or model_name == 'resnet50_imagenet':
            print("Using ResNet50...")
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif model_name == 'resnet50v2' or model_name == 'resnet50_imagenet1Kv2':
            print("Using ResNet50v2...")
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        elif model_name == 'resnet101':
            print("Using ResNet101...")
            model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V1)
        elif model_name == 'resnet101v2' or model_name == 'resnet101_imagenet1Kv2':
            print("Using ResNet101v2...")
            model = models.resnet101(weights=models.ResNet101_Weights.IMAGENET1K_V2)
        elif model_name == 'resnet152':
            print("Using ResNet152...")
            model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V1)
        elif model_name == 'resnet152v2' or model_name == 'resnet152_imagenet1Kv2':
            print("Using ResNet152v2...")
            model = models.resnet152(weights=models.ResNet152_Weights.IMAGENET1K_V2)
        elif mode == 'zero-shot' and not model_name.endswith('_places365'):
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'resnet', checkpoint_path)
            # Create model base
            if model_name.startswith('resnet18'):
                model = models.resnet18()  # Initialize model without weights
            elif model_name.startswith('resnet34'):
                model = models.resnet34()  # Initialize model without weights
            elif model_name.startswith('resnet50'):
                model = models.resnet50()  # Initialize model without weights
            elif model_name.startswith('resnet101'):
                model = models.resnet101()  # Initialize model without weights
            elif model_name.startswith('resnet152'):
                model = models.resnet152()  # Initialize model without weights
            elif model_name.endswith('_places365'):
                # For Places365 models, we need to load the architecture first
                arch = model_name.replace('_places365', '')
                if arch == 'resnet18':
                    model = models.resnet18(num_classes=365)  # Initialize model with correct number of classes
                elif arch == 'resnet50':
                    model = models.resnet50(num_classes=365)
                else:
                    raise ValueError(f"Unsupported Places365 ResNet variant: {arch}")
            else:
                raise ValueError(f"Unsupported ResNet variant: {model_name}")

            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Checkpoint not found for {model_name}: {checkpoint_path}\n"
                    f"Please ensure the checkpoint exists or provide a valid path."
                )

            #modify classifier for the number of classes
            model.fc = nn.Linear(model.fc.in_features, num_classes)

            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # Load state dict into the model
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for ResNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for ResNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify final fully connected layer
        if mode == 'train' or checkpoint_path is None:
            model.fc = nn.Linear(model.fc.in_features, num_classes)

    # VGG family
    elif model_name.startswith('vgg'):
        if model_name == 'vgg16' or model_name == 'vgg16_imagenet':
            print("Using VGG16...")
            model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg16_bn':
            print("Using VGG16 with batch normalization...")
            model = models.vgg16_bn(weights=models.VGG16_BN_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg19':
            print("Using VGG19...")
            model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg19_bn':
            print("Using VGG19 with batch normalization...")
            model = models.vgg19_bn(weights=models.VGG19_BN_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg11':
            print("Using VGG11...")
            model = models.vgg11(weights=models.VGG11_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg11_bn':
            print("Using VGG11 with batch normalization...")
            model = models.vgg11_bn(weights=models.VGG11_BN_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg13':
            print("Using VGG13...")
            model = models.vgg13(weights=models.VGG13_Weights.IMAGENET1K_V1)
        elif model_name == 'vgg13_bn':
            print("Using VGG13 with batch normalization...")
            model = models.vgg13_bn(weights=models.VGG13_BN_Weights.IMAGENET1K_V1)

        else:
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'vgg', checkpoint_path)
            # Create model base
            if model_name.startswith('vgg16_bn'):
                model = models.vgg16_bn()  # Initialize model without weights
            elif model_name.startswith('vgg13_bn'):
                model = models.vgg13_bn()  # Initialize model without weights
            elif model_name.startswith('vgg11_bn'):
                model = models.vgg11_bn()  # Initialize model without weights
            elif model_name.startswith('vgg16'):
                model = models.vgg16()  # Initialize model without weights
            elif model_name.startswith('vgg19'):
                model = models.vgg19()  # Initialize model without weights
            elif model_name.startswith('vgg11'):
                model = models.vgg11()  # Initialize model without weights
            elif model_name.startswith('vgg13'):
                model = models.vgg13()  # Initialize model without weights
            else:
                raise ValueError(f"Unsupported VGG variant: {model_name}")

            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Checkpoint not found for {model_name}: {checkpoint_path}\n"
                    f"Please ensure the checkpoint exists or provide a valid path."
                )

            # modify classifier for the number of classes
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # Load state dict into the model
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")
        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for VGG...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for VGG...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

        if mode == 'train' or checkpoint_path is None:
            model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    # EfficientNet family
    elif model_name.startswith('efficientnet'):
        if model_name == 'efficientnet_b0':
            print("Using EfficientNet-B0...")
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b1':
            print("Using EfficientNet-B1...")
            # EfficientNet-B1 has two sets of weights: IMAGENET1K_V1 and IMAGENET1K_V2
            model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V1,) # has Imagenet1K_V2 weights
        elif model_name == 'efficientnet_b1v2' or model_name == 'efficientnet_b1_imagenet1Kv2':
            print("Using EfficientNet-B1v2...")
            model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V2)
        elif model_name == 'efficientnet_b2':
            print("Using EfficientNet-B2...")
            model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b3' or model_name == 'efficientnet_b3_imagenet':
            print("Using EfficientNet-B3...")
            model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b4':
            print("Using EfficientNet-B4...")
            model = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b5':
            print("Using EfficientNet-B5...")
            model = models.efficientnet_b5(weights=models.EfficientNet_B5_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b6':
            print("Using EfficientNet-B6...")
            model = models.efficientnet_b6(weights=models.EfficientNet_B6_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_b7':
            print("Using EfficientNet-B7...")
            model = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_v2_s':
            print("Using EfficientNet-V2-S...")
            model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_v2_m':
            print("Using EfficientNet-V2-M...")
            model = models.efficientnet_v2_m(weights=models.EfficientNet_V2_M_Weights.IMAGENET1K_V1)
        elif model_name == 'efficientnet_v2_l':
            print("Using EfficientNet-V2-L...")
            model = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.IMAGENET1K_V1)

        # elif model_name == 'efficientnet_b3_20250520_022026':
            # print("Using EfficientNet-B3 (2025-05-20) from checkpoint...")
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'efficientnet', checkpoint_path)
            #create model base
            if model_name.startswith('efficientnet_b0'):
                model = models.efficientnet_b0()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b1'):
                model = models.efficientnet_b1()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b2'):
                model = models.efficientnet_b2()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b3'):
                model = models.efficientnet_b3()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b4'):
                model = models.efficientnet_b4()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b5'):
                model = models.efficientnet_b5()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b6'):
                model = models.efficientnet_b6()  # Initialize model without weights
            elif model_name.startswith('efficientnet_b7'):
                model = models.efficientnet_b7()  # Initialize model without weights

            # Modify classifier
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)

            #Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for EfficientNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for EfficientNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

    #     # Modify classifier
        if mode == 'train' or checkpoint_path is None:
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)

    #=============================================================
    # Patch the StochasticDepth
    # =============================================================

        for module in model.modules():
            if 'StochasticDepth' in module.__class__.__name__:
                # Monkey-patch the forward method to avoid in-place ops
                original_forward = module.forward
                def new_forward(self, x):
                    out = original_forward(x)
                    return out  # Don't modify in-place
                module.forward = new_forward.__get__(module, module.__class__)

        # Also need to patch the FusedMBConv and MBConv forward methods
        # The issue is in efficientnet.py line 225 where it does: result += input
        # We need to make a copy instead

        import types

        def patch_mbconv_forward(module):
            """Patch MBConv blocks to avoid in-place operations"""
            if hasattr(module, 'use_res_connect') and module.use_res_connect:
                original_forward = module.forward

                def patched_forward(self, input):
                    result = self.block(input)
                    result = self.stochastic_depth(result)
                    # Change from: result += input
                    # To: result = result + input (out-of-place)
                    result = result + input
                    return result

                module.forward = types.MethodType(patched_forward, module)

        # Apply the patch to all MBConv blocks
        for module in model.modules():
            if 'MBConv' in module.__class__.__name__:
                patch_mbconv_forward(module)
        #=============================================================

    # DenseNet family
    elif model_name.startswith('densenet'):
        if model_name == 'densenet121':
            print("Using DenseNet121...")
            model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        elif model_name == 'densenet161' or model_name == 'densenet161_imagenet':
            print("Using DenseNet161...")
            model = models.densenet161(weights=models.DenseNet161_Weights.IMAGENET1K_V1)
        elif model_name == 'densenet169':
            print("Using DenseNet169...")
            model = models.densenet169(weights=models.DenseNet169_Weights.IMAGENET1K_V1)
        elif model_name == 'densenet201':
            print("Using DenseNet201...")
            model = models.densenet201(weights=models.DenseNet201_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for DenseNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for DenseNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

        # Modify classifier
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)

    # MobileNet family
    elif model_name.startswith('mobilenet'):
        if model_name == 'mobilenet_v2' or model_name == 'mobilenet_v2_imagenet':
            print("Using MobileNetV2...")
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        elif model_name == 'mobilenet_v3_small':
            print("Using MobileNetV3-Small...")
            model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        elif model_name == 'mobilenet_v3_large':
            print("Using MobileNetV3-Large...")
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        elif model_name == 'mobilenet_v3_largev2' or model_name == 'mobilenet_v3_large_imagenet1Kv2':
            print("Using MobileNetV3-Largev2...")
            model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'mobilenet', checkpoint_path)
            # Create model base
            if model_name.startswith('mobilenet_v3_largev2') or model_name.startswith('mobilenet_v3_large_imagenet1Kv2'):
                model = models.mobilenet_v3_large(weights=None)
            elif model_name.startswith('mobilenet_v3_large'):
                model = models.mobilenet_v3_large(weights=None)
            elif model_name.startswith('mobilenet_v2'):
                model = models.mobilenet_v2(weights=None)
            else:
                raise ValueError(f"Unsupported model_name for MobileNet checkpoint loading: {model_name}")

            # Modify classifier
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

            # Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                missing, unexpected = model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Missing keys when loading checkpoint: {missing}")
                print(f"Unexpected keys when loading checkpoint: {unexpected}")
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for MobileNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for MobileNet...")

            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # Fix inplace issues BEFORE replacing activations
            # ✅ STEP 1: First disable ALL inplace operations in the pretrained model
            print(f"\n🔧 Disabling all inplace operations in pretrained model...")
            disable_inplace_operations(model)

            # ✅ STEP 2: Replace activations with inplace=False
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            # ✅ STEP 3: Fix MobileNet InvertedResidual blocks
            print(f"\n🔧 Fixing MobileNet InvertedResidual blocks...")
            fix_mobilenet_inplace(model)

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")
            print("="*50)

        # Modify classifier
        if mode == 'train' or checkpoint_path is None:
            # print("🔄 Modifying classifier for MobileNetV3-Large...")
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

    # ShuffleNet family
    elif model_name.startswith('shufflenet'):
        if model_name == 'shufflenet_v2_x0_5':
            print("Using ShuffleNetV2 x0.5...")
            model = models.shufflenet_v2_x0_5(weights=models.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1)
        elif model_name == 'shufflenet_v2_x1_0':
            print("Using ShuffleNetV2 x1.0...")
            model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1)
        elif model_name == 'shufflenet_v2_x1_5' or model_name == 'shufflenet_v2_x1_5_imagenet':
            print("Using ShuffleNetV2 x1.5...")
            model = models.shufflenet_v2_x1_5(weights=models.ShuffleNet_V2_X1_5_Weights.IMAGENET1K_V1)
        elif model_name == 'shufflenet_v2_x2_0':
            print("Using ShuffleNetV2 x2.0...")
            model = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for ShuffleNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for ShuffleNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

        # Modify classifier
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    #RegNet family
    elif model_name.startswith('regnet'):
        if model_name == 'regnet_x_400mf':
            print("Using RegNetX-400MF...")
            model = models.regnet_x_400mf(weights=models.RegNet_X_400MF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_x_400mfv2' or model_name == 'regnet_x_400mf_imagenet1Kv2':
            print("Using RegNetX-400MFv2...")
            model = models.regnet_x_400mf(weights=models.RegNet_X_400MF_Weights.IMAGENET1K_V2)
        # elif model_name == 'regnet_x_800mf':
        #     print("Using RegNetX-800MF...")
        #     model = models.regnet_x_800mf(weights=models.RegNet_X_800MF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_x_1_6gf':
            print("Using RegNetX-1.6GF...")
            model = models.regnet_x_1_6gf(weights=models.RegNet_X_1_6GF_Weights.IMAGENET1K_V1)
        # elif model_name == 'regnet_x_3_2gf':
        #     print("Using RegNetX-3.2GF...")
        #     model = models.regnet_x_3_2gf(weights=models.RegNet_X_3_2GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_x_8gf':
            print("Using RegNetX-8GF...")
            model = models.regnet_x_8gf(weights=models.RegNet_X_8GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_x_16gf'  or model_name == 'regnet_x_16gf_imagenet':
            print("Using RegNetX-16GF...")
            model = models.regnet_x_16gf(weights=models.RegNet_X_16GF_Weights.IMAGENET1K_V1)
        # elif model_name == 'regnet_x_16gfv2':
        #     print("Using RegNetX-16GFv2...")
        #     model = models.regnet_x_16gf(weights=models.RegNet_X_16GF_Weights.IMAGENET1K_V2)
        # elif model_name == 'regnet_x_32gf':
        #     print("Using RegNetX-32GF...")
        #     model = models.regnet_x_32gf(weights=models.RegNet_X_32GF_Weights.IMAGENET1K_V1)
        # elif model_name == 'regnet_y_400mf':
        #     print("Using RegNetY-400MF...")
        #     model = models.regnet_y_400mf(weights=models.RegNet_Y_400MF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_y_800mf':
            print("Using RegNetY-800MF...")
            model = models.regnet_y_800mf(weights=models.RegNet_Y_800MF_Weights.IMAGENET1K_V1)
        # elif model_name == 'regnet_y_1_6gf':
        #     print("Using RegNetY-1.6GF...")
        #     model = models.regnet_y_1_6gf(weights=models.RegNet_Y_1_6GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_y_3_2gf':
            print("Using RegNetY-3.2GF...")
            model = models.regnet_y_3_2gf(weights=models.RegNet_Y_3_2GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_y_3_2gfv2' or model_name == 'regnet_y_3_2gf_imagenet1Kv2':
            print("Using RegNetY-3.2GFv2...")
            model = models.regnet_y_3_2gf(weights=models.RegNet_Y_3_2GF_Weights.IMAGENET1K_V2)
        elif model_name == 'regnet_y_8gf':
            print("Using RegNetY-8GF...")
            model = models.regnet_y_8gf(weights=models.RegNet_Y_8GF_Weights.IMAGENET1K_V1)
        # elif model_name == 'regnet_y_16gf':
        #     print("Using RegNetY-16GF...")
        #     model = models.regnet_y_16gf(weights=models.RegNet_Y_16GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_y_32gf':
            print("Using RegNetY-32GF...")
            model = models.regnet_y_32gf(weights=models.RegNet_Y_32GF_Weights.IMAGENET1K_V1)
        elif model_name == 'regnet_y_128gf':
            print("Using RegNetY-128GF...")
            model = models.regnet_y_128gf(weights=models.RegNet_Y_128GF_Weights.IMAGENET1K_SWAG_E2E_V1)
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'regnet', checkpoint_path)
            # Create model base
            if model_name.startswith('regnet_x_400mf'):
                model = models.regnet_x_400mf()  # Initialize model without weights
            elif model_name.startswith('regnet_x_1_6gf'):
                model = models.regnet_x_1_6gf()  # Initialize model without weights

            # Modify classifier
            model.fc = nn.Linear(model.fc.in_features, num_classes)

            # Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for RegNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for RegNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # # Modify classifier - use the correct attribute for RegNet
        if mode == 'train' or checkpoint_path is None:
            print(f"🔄 Modifying classifier for {model_name}...")
            model.fc = nn.Linear(model.fc.in_features, num_classes)

    # ConvNeXt family
    elif model_name.startswith('convnext'):
        if model_name == 'convnext_tiny':
            print("Using ConvNeXt-Tiny...")
            model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        elif model_name == 'convnext_small' or model_name == 'convnext_small_imagenet':
            print("Using ConvNeXt-Small...")
            model = models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        elif model_name == 'convnext_base':
            print("Using ConvNeXt-Base...")
            model = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        elif model_name == 'convnext_large':
            print("Using ConvNeXt-Large...")
            model = models.convnext_large(weights=models.ConvNeXt_Large_Weights.IMAGENET1K_V1)
        # elif model_name == 'convnext_base_20250602_035851' or model_name == 'convnext_large_20250602_044856':
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'convnext', checkpoint_path)
            #create model base
            if model_name.startswith('convnext_base'):
                model = models.convnext_base()  # Initialize model without weights
            elif model_name.startswith('convnext_large'):
                model = models.convnext_large()  # Initialize model without weights
            elif model_name.startswith('convnext_small'):
                model = models.convnext_small()  # Initialize model without weights
            elif model_name.startswith('convnext_tiny'):
                model = models.convnext_tiny()  # Initialize model without weights

            # Modify classifier
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)

            #Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print(f"✅ Checkpoint weights for {model_name} loaded successfully")


        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for ConvNeXt...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for ConvNeXt...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify classifier
        if mode == 'train' or checkpoint_path is None:
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)


    # Vision Transformer family
    elif model_name.startswith('vit'):
        if model_name == 'vit_b_16':
            print("Using ViT-B/16...")
            model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        elif model_name == 'vit_b_16_e2e':
            print("Using ViT-B/16 with end-to-end training...")
            model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1)
        elif model_name == 'vit_b_32':
            print("Using ViT-B/32...")
            model = models.vit_b_32(weights=models.ViT_B_32_Weights.IMAGENET1K_V1)
        elif model_name == 'vit_l_16' or model_name == 'vit_l_16_imagenet':
            print("Using ViT-L/16...")
            model = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_V1)
        elif model_name == 'vit_l_16_e2e':
            print("Using ViT-L/16 with end-to-end training...")
            model = models.vit_l_16(weights=models.ViT_L_16_Weights.IMAGENET1K_SWAG_E2E_V1)
        elif model_name == 'vit_l_32':
            print("Using ViT-L/32...")
            model = models.vit_l_32(weights=models.ViT_L_32_Weights.IMAGENET1K_V1)
        elif model_name == 'vit_h_14_e2e':
            print("Using ViT-H/14 with end-to-end training...")
            model = models.vit_h_14(weights=models.ViT_H_14_Weights.IMAGENET1K_SWAG_E2E_V1)
        elif model_name == 'vit_h_14_linear':
            print("Using ViT-H/14 with linear head...")
            model = models.vit_h_14(weights=models.ViT_H_14_Weights.IMAGENET1K_SWAG_LINEAR_V1)
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'vit', checkpoint_path)
            #create model base
            if model_name.startswith('vit_b_32'):
                model = models.vit_b_32()  # Initialize model without weights
            elif model_name.startswith('vit_l_16'):
                model = models.vit_l_16()  # Initialize model without weights
            else:
                raise ValueError(f"Unsupported model_name for ViT checkpoint loading: {model_name}")

            # Modify head
            model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

            #Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print("✅ Checkpoint weights for ViT-L/16 (2025-10-16) loaded successfully")

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for ViT...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for ViT...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify head
        if mode == 'train' or checkpoint_path is None:
            print("✅ Modifying ViT head for linear probing...")
            model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    # Swin Transformer family
    elif model_name.startswith('swin'):
        if model_name == 'swin_t':
            print("Using Swin-T...")
            model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)
        elif model_name == 'swin_s':
            print("Using Swin-S...")
            model = models.swin_s(weights=models.Swin_S_Weights.IMAGENET1K_V1)
        elif model_name == 'swin_b' or model_name == 'swin_b_imagenet':
            print("Using Swin-B...")
            model = models.swin_b(weights=models.Swin_B_Weights.IMAGENET1K_V1)
        elif model_name == 'swin_v2_t':
            print("Using Swin-V2-T...")
            model = models.swin_v2_t(weights=models.Swin_V2_T_Weights.IMAGENET1K_V1)
        elif model_name == 'swin_v2_s':
            print("Using Swin-V2-S...")
            model = models.swin_v2_s(weights=models.Swin_V2_S_Weights.IMAGENET1K_V1)
        elif model_name == 'swin_v2_b':
            print("Using Swin-V2-B...")
            model = models.swin_v2_b(weights=models.Swin_V2_B_Weights.IMAGENET1K_V1)
        elif mode == 'zero-shot':
            print(f"Using {model_name} from checkpoint...")
            checkpoint_path = resolve_checkpoint(model_name, 'swin', checkpoint_path)
            # Create model base
            if model_name.startswith('swin_v2_t'):
                model = models.swin_v2_t()  # Initialize model without weights
            elif model_name.startswith('swin_v2_s'):
                model = models.swin_v2_s()  # Initialize model without weights
            elif model_name.startswith('swin_v2_b'):
                print("Initializing Swin-V2-B model base for checkpoint loading...")
                model = models.swin_v2_b()  # Initialize model without weights
            else:
                raise ValueError(f"Unsupported model_name for Swin checkpoint loading: {model_name}")

            # Modify head
            model.head = nn.Linear(model.head.in_features, num_classes)
            print(f"Modified head: {model.head}")

            #Load model from checkpoint
            print(f"Loading checkpoint weights from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

            # NEW (correct):
            if 'model_state_dict' in state_dict:
                # Checkpoint is wrapped with metadata
                missing, unexpected = model.load_state_dict(state_dict['model_state_dict'], strict=False)
                print(f"Missing keys when loading checkpoint: {missing}")
                print(f"Unexpected keys when loading checkpoint: {unexpected}")
                print(f"Loaded model weights from epoch {state_dict.get('epoch', 'unknown')}")
            else:
                # Checkpoint contains only model weights
                model.load_state_dict(state_dict)

            print("✅ Checkpoint weights for Swin loaded successfully")
        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for Swin...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for Swin...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify head
        if mode == 'train' or checkpoint_path is None:
            print("✅ Modifying Swin-V2 head for linear probing...")
            model.head = nn.Linear(model.head.in_features, num_classes)
            print(f"🔄 Modified head: {model.head}")

    # MaxViT family
    elif model_name.startswith('maxvit'):
        if model_name == 'maxvit_t' or model_name == 'maxvit_t_imagenet':
            print("Using MaxViT-T...")
            model = models.maxvit_t(weights=models.MaxVit_T_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for MaxViT...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for MaxViT...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Inspect the classifier structure
        print(f"Classifier type: {type(model.classifier)}")

        # Since model.classifier is a Sequential, we need to find the last linear layer
        if isinstance(model.classifier, nn.Sequential):
            # Find the last linear layer in the sequential container
            for i in range(len(model.classifier) - 1, -1, -1):
                if isinstance(model.classifier[i], nn.Linear):
                    in_features = model.classifier[i].in_features

                    # Replace the last linear layer
                    model.classifier[i] = nn.Linear(in_features, num_classes)
                    print(f"Modified classifier[{i}]: in_features={in_features}, out_features={num_classes}")
                    break
            else:
                # If no linear layer is found
                raise ValueError("Could not find a Linear layer in the classifier sequential")
        else:
            # Fallback for unexpected structure
            print("Unexpected classifier structure. Printing model:")
            print(model)
            raise ValueError("MaxViT classifier is not a Sequential as expected")

    # ResNeXt family
    elif model_name.startswith('resnext'):
        if model_name == 'resnext50_32x4d' or model_name == 'resnext50_32x4d_imagenet':
            print("Using ResNeXt50 32x4d...")
            model = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
        elif model_name == 'resnext50_32x4dv2' or model_name == 'resnext50_32x4d_imagenet1Kv2':
            print("Using ResNeXt50 32x4d v2...")
            model = models.resnext50_32x4d(weights=models.ResNeXt50_32X4D_Weights.IMAGENET1K_V2)
        elif model_name == 'resnext101_32x8d':
            print("Using ResNeXt101 32x8d...")
            model = models.resnext101_32x8d(weights=models.ResNeXt101_32X8D_Weights.IMAGENET1K_V1)
        elif model_name == 'resnext101_32x8dv2' or model_name == 'resnext101_32x8d_imagenet1Kv2':
            print("Using ResNeXt101 32x8d v2...")
            model = models.resnext101_32x8d(weights=models.ResNeXt101_32X8D_Weights.IMAGENET1K_V2)
        elif model_name == 'resnext101_64x4d':
            print("Using ResNeXt101 64x4d...")
            model = models.resnext101_64x4d(weights=models.ResNeXt101_64X4D_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for ResNeXt...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for ResNeXt...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify fully connected layer
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # InceptionV3
    elif model_name == 'inception_v3' or model_name == "inception_v3_imagenet":
        print("Using InceptionV3...")
        model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for InceptionV3...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for InceptionV3...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify classifier - InceptionV3 has a different classifier structure
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Wide ResNet
    elif model_name == 'wide_resnet50_2' or model_name == 'wide_resnet50_2_imagenet':
        print("Using Wide ResNet-50-2...")
        model = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V2)


        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for Wide ResNet-50-2...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for Wide ResNet-50-2...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify classifier
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # AlexNet
    elif model_name.lower() == 'alexnet' or model_name.lower() == "alexnet_imagenet":
        print("Using AlexNet...")
        model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for AlexNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for AlexNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")


        # Modify classifier - AlexNet classifier is a sequential block with the final layer at index 6
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, num_classes)

    # GoogLeNet
    elif model_name == 'googlenet' or model_name == "googlenet_imagenet":
        print("Using GoogLeNet...")
        model = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for GoogLeNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for GoogLeNet...")

            # Print a few module types before replacement
            print("="*50)
            print(f"\n[Before Replacement]")
            print("GoogLeNet uses functional F.relu() in BasicConv2d modules")

            # ✅ Use special replacement for GoogLeNet
            print(f"\n🔄 Replacing functional ReLU with {act_class.__name__}...")
            replaced_count = replace_activation(model, model_name, act_class, act_kwargs, verbose=True)

            print(f"\n[After Replacement]")
            print(f"✅ {replaced_count} BasicConv2d modules now use {act_class.__name__}")
            print("="*50)

        # Modify classifier
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    # MNASNet
    elif model_name == 'mnasnet1_3':
        print("Using MNASNet 1.3...")
        model = models.mnasnet1_3(weights=models.MNASNet1_3_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for MNASNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for MNASNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

        # Get the classifier structure
        print(f"Classifier type: {type(model.classifier).__name__}")

        # Modify classifier - handle if it's a Sequential
        if isinstance(model.classifier, nn.Sequential):
            # Find the last linear layer in the classifier
            last_layer = None
            for i, layer in enumerate(model.classifier):
                if isinstance(layer, nn.Linear):
                    last_layer = i

            if last_layer is not None:
                in_features = model.classifier[last_layer].in_features
                model.classifier[last_layer] = nn.Linear(in_features, num_classes)
                print(f"Modified classifier[{last_layer}]: in_features={in_features}, out_features={num_classes}")
            else:
                raise ValueError(f"Could not find a Linear layer in {model_name}'s classifier")
        else:
            # It's a single Linear layer
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, num_classes)
            print(f"Modified classifier: in_features={in_features}, out_features={num_classes}")

    # SqueezeNet
    elif model_name == 'squeezenet1_0' or model_name == "squeezenet1_0_imagenet":
        print("Using SqueezeNet 1.0...")
        model = models.squeezenet1_0(weights=models.SqueezeNet1_0_Weights.IMAGENET1K_V1)

        #===============================================
        # Disable inplace operations if needed
        #===============================================

        if activation == 'default':
            print("Using default activation for SqueezeNet...")
            # No replacement needed
        else:
            print(f"Custom activation '{activation}' requested for SqueezeNet...")
            # Print a few module types before replacement
            print("="*50)
            print("\n[Before Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

            print("\n")

            # ✅ Perform replacement (UNCOMMENTED and with correct args)
            original_activation = get_model_default_activation(model)
            print(f"✅ Original activation: {original_activation}")
            print(f"\n🔄 Replacing {original_activation} with {act_class.__name__}...")
            replace_activation(model, model_name, act_class, act_kwargs, verbose=True)  # Pass model_name here!

            print("\n[After Replacement]")
            for i, (name, module) in enumerate(model.named_modules()):
                if i < 15:
                    print(f"index {i}: {name}: {type(module).__name__}")

        # SqueezeNet has a different classifier structure
        # It uses a Conv2d layer instead of Linear
        model.classifier[1] = nn.Conv2d(
            model.classifier[1].in_channels,
            num_classes,
            kernel_size=1
        )

    elif model_name.endswith('_places365') or model_name.endswith('_hybrid1365'):
        # Built in the Places365 section above
        pass

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Initialize warmup if specified
    # if warmup_epochs > 0:
    #     print(f"Initializing model for {warmup_epochs} warmup epochs...")
    #     print("Freezing all parameters during warmup...")
    #     for param in model.parameters():
    #         # print(f"Freezing all parameters: {param.shape}")
    #         # Freeze all parameters during warmup
    #         param.requires_grad = False

    # Apply dropout to the model
    if dropout_rate > 0.0:
        print(f"Applying {dropout_type} dropout with rate {dropout_rate}...")
        model = apply_dropout(model, dropout_rate, dropout_type)
    else:
        print("[DROPOUT] Dropout rate is 0.0 — no changes made.")

    return model


# ============================================================
# DOWNLOAD HELPER FUNCTION (Optional)
# ============================================================

def download_places365_model(arch='resnet50', save_dir='./pretrained_models'):
    """
    Helper function to download Places365 models.

    Args:
        arch: Architecture name ('resnet18', 'resnet50', 'resnet152', 'vgg16',
              'alexnet', 'googlenet', 'densenet161')
        save_dir: Directory to save the model
    """
    import urllib.request
    import os

    model_urls = {
        'resnet18': 'http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar',
        'resnet50': 'http://places2.csail.mit.edu/models_places365/resnet50_places365.pth.tar',
        'resnet152': 'http://places2.csail.mit.edu/models_places365/resnet152_places365.pth.tar',
        'vgg16': 'http://places2.csail.mit.edu/models_places365/vgg16_places365.pth.tar',
        'alexnet': 'http://places2.csail.mit.edu/models_places365/alexnet_places365.pth.tar',
        'googlenet': 'http://places2.csail.mit.edu/models_places365/googlenet_places365.pth.tar',
        'densenet161': 'http://places2.csail.mit.edu/models_places365/densenet161_places365.pth.tar',
        # Hybrid models (Places365 + ImageNet = 1365 classes)
        'vgg16_hybrid': 'http://places2.csail.mit.edu/models_places365/vgg16_hybrid1365.pth.tar',
        'resnet152_hybrid': 'http://places2.csail.mit.edu/models_places365/resnet152_hybrid1365.pth.tar',
    }

    if arch not in model_urls:
        raise ValueError(f"Unknown architecture: {arch}. Choose from {list(model_urls.keys())}")

    os.makedirs(save_dir, exist_ok=True)

    # Handle naming
    if '_hybrid' in arch:
        save_path = os.path.join(save_dir, f"{arch.replace('_hybrid', '')}_hybrid1365.pth.tar")
    else:
        save_path = os.path.join(save_dir, f"{arch}_places365.pth.tar")

    if os.path.exists(save_path):
        print(f"Model already exists at {save_path}")
        return save_path

    print(f"Downloading {arch} Places365 model...")
    print(f"URL: {model_urls[arch]}")
    print(f"Saving to: {save_path}")

    urllib.request.urlretrieve(model_urls[arch], save_path)
    print("✅ Download complete!")

    return save_path
