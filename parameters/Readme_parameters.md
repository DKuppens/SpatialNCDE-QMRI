# Description

An overview for the parameterfile used for training the models.

# Data

The structuring for the data parameters are the same as in the original implementation.

# Data Preprocessing

Data preprocessing parameters remains the same as in the original implementation.

# Model

## General Parameters

- ```family -> string```:
  Specifies the main model architecture to use for training. Several options:
    - 1dNCDE: one dimensional NCDE model
    - SpatialNCDE: multi dimensional NCDE
    - unet: UNet for variable sequence length input: feeds each acquisition separately then takes the max over the sequence as final outpt.

- ```pretrained```:
  whether the model is pretrained or not.
- ```dimensions```:
  image dimensionality of the model, either 1, 2, or 3

## Model specific parameters

### NCDE

- NCDE Models (both regular and spatial):
  - ```precursor -> dict```: \
    Contains the parameters for the model type being used as precursor network.
    Leave empty or make null for to not use any precursor network.
    Entries in the dictionary are the same parameters as used for the standalone model, see respective sections.
  - ```CDE -> dict```: \
    Specifies the parameters for the initial network.
    - ```type -> str```:  
     Which type of network to use for the CDE function. Options:
      - Linear
    - ```input_channels -> int```: \
      Input channels of the data (generally 3). Must be the same as the ```input_dim``` of the initial network. 
      When a precursor network is used, must be the same as the output dimensions of the precursor network
    - ```hidden_dim -> int```: \
      Output dimension of the CDE network. Must be the same as the output_dim of the initial network
    - ```layer_dims -> list[int]```: \
      The output dimensionality of the hidden layers, excluding the in- and output layers. 
      Also determines the number of hidden layers. If list is empty, network will only consist of an input and output layer,
      otherwise number of layers is equal to 2 + ```len(layer_dims)```
    - ```atol -> float```: \
      Absolute error tolerance of the CDE
    - ```rtol -> float```: \
      Relative error tolerance of the CDE
    - ```interpolation -> string```: \
      which interpolation to use for the CDE. Options:
      - Cubic
    - ```scheduler -> dict```:  \
      Scheduler for the error tolerance during training:
      - milestones -> list[int]: list of the epoch number at which to perform the scheduling step
      - gamma -> float: factor by which to reduce (or increase) the error tolerance each step
  - ```initial -> dict```: \
    Parameters to use for the initial network.
    - ```type -> str```: \
      Which type of network to use for the initial network. Options:
      - Linear
    - ```input_dim -> int```: \
      Input channels of the data. Must be the same as the input channels of the CDE
    - ```output_dim -> int```: \
      Out dimension of the data. Must be the same as the hidden_dim of the CDE
    - ```layer_dims -> list[int]```: \
      List containing the output dimensions of each hidden layer
  - ```readout -> dict```: \
    Specifies the parameters for the readout network. Entries are the same as those used for the standalone model, see respective sections

### UNet
- ```type -> string```: \
  The type of UNet to use. Options:
  - UNet2d: \
  Uses a two-dimensional UNet.
  - UNet3d: \
  Uses a three-dimensional UNet
  - UNet2dFixed
  Uses a two-dimensional UNet for a fixed sequence length.
  - UNet3dFixed
  Uses a three-dimensional UNet for a fixed sequence length
- ```min_patch_size -> int```: \
  The smallest patch size that can be used as input. This also determines the depth and size of the UNet. Options:
  - 4: \
  Gives a UNet with three down- and upsampling layers.
  - 8: \
  Gives a UNet with four down- and upsampling layers.
  - 16: \
  Gives a UNet with five down- and upsampling layers.
- ```forward_padding -> int```: \
  Determines how many pixels should be cut of the output patch *at all axes*.
  Dimensions will be reduced by 2 * ```forward_padding``` along all axes.
- ```input_channels -> int:``` \
  Number of input channels of the data. If the UNet is used as a precursor, or as standalone for variable sequence length
  this should generally equal 3. If used as standalone for fixed sequence length, should be equal to the number acquisitions.
  If used as a readout, should be equal to ```hidden_dim``` of the CDE.
- ```output_channels -> int``` \
  Numer of output channels of the UNet. If used as a precursor, should equal ```input_channels``` of the CDE. 
  If used as readout or standalone network, should be equal to number of parameters to predict.
- ```batch_norm -> bool``` \
  Whether to use batch normalization layers or not.
- ```pre_trained -> dict``` \
  Whether to use a pretrained UNet or not.
  - ```path -> string``` \
    Path where the pretrained model is saved.
  - ```freeze -> bool``` \
    Whether to use freeze the pretrained layers or allow them to be finetuned.

### Vision Transformer

- ```num_channels -> int``` \
  Number of input channels. If used as precursor or standalone, generally 3. If used as readout, equal to ```hidden_dim``` of CDE.
- ```embed_dim -> int``` \
  Dimensionality of input and attention feature vectors.
- ```hidden_dim -> int``` \
  Dimensionality of hidden layer in feed-forward network.
- ```num_heads -> int``` \
  Number of attention heads to use.
- ```num_layers -> int``` \
  Number of layers in the transformer.
- ```patch_size -> int``` \
  The side length of the mini patches.
- ```num_patches -> int``` \
  The number of mini patches your input image/patch will be split into. Should be (W / ```patch_size```) * (H / ```patch_size```)
- ```num_outputs -> int``` \
  The output dimension of the network. If the network is used as a standalone or readout network, generally equal to 4.
  If used as a precursor, should be equal to ```input_channels``` of the CDE.
- ```dropout -> float``` \ 
  The dropout rate to apply on the feed-forward network and input encoding.

## QMRI-Fit

The structure for this section should be unchanged from the original implementation.

### Training
- ```model_checkpoint_interval -> int``` \
  The interval at which to save checkpoints of the model.
- ```early_stopping_threshold -> int``` \
  After how many epochs of no improvement the training should be stopped. If this number is equal to, or larger then, the 
  total number of epochs, no early stopping is applied.
- ```precursor_warmup -> int``` \
  Number of epochs that only the precursor network should be trained for. Gets added to the total number of training epochs.
- ```batch_size -> int``` \
  The batch size during training.
- ```epochs -> int``` \
  Maximum number of epochs to train for.
- ```optimizer -> dict```
  Parameters for the optimizer.
  - ```type -> string``` \
    Which optimizer to use. Options:
    - Adam
  - ```learning_rate -> float``` \
    Learning rate to use.
  - ```individual_lrs -> dict``` \
    Sets the learning rate per component of the network. \
    If a component does not have a specific learning rate it will default to the  ```learning_rate``` parameter.
    - ```precursor -> float``` \
      The learning rate for the precursor network.
    - ```initial -> float``` \
      The learning rate for the initial network.
    - ```CDE -> float``` \
      The learning rate for the CDE network.
    - ```readout -> float``` \
      The learning rate for the readout network.
  - ```scheduler -> dict``` \
    The parameters for the learning rate scheduler to use.
    - ```scheduler -> string``` \
      Which scheduler to use. Options:
      - Multistep
      - Step
    - ```milestones -> list[int]``` \
      For multistep scheduler. At which epochs to change the learning rate.
    - ```step -> list[int]``` \
      For step scheduler. The interval at which the learning rate should be updated.
    - ```gamma -> float``` \
      Factor with which to update the learning rate each scheduling step.
    - ```verbose -> bool``` \
      Whether to print when updating learning rate.
- ```loss -> dict``` \
  Which loss metrics to use during training loop, and their parameters. \
  Shared parameters:
  - ```optimize -> bool ``` \
    Whether to optimize over this loss function or only compute it for logging 
    and not take it into account for the backward pass
  - ```factor -> float ``` \
    The factor to determine how much this metric should contribute to the overall loss.
    Used to balance the different loss terms
  - ```reduction -> string``` \
    Used to determine which type of reduction to apply to the loss computation. \
    Used by all loss supported loss modules but the SSIM loss. \
    For more details see pytorch documentation of loss modules. \
    Supported options:
    - ```"none"``` \
      Applies no reduction so the loss is returned in the same shape as the input. \
  Specific loss modules:
  - ```MAE -> dict``` \
    Mean Absolute Error, or L1 loss. Parameters can be found in the
    [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.nn.MSELoss.html), and the shared parameters.
  - ```MSE -> dict``` \
    Mean Squared Error, or L2 loss. Parameters can be found in the 
    [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.nn.L1Loss.html), and the shared parameters.
  - ```RMSE -> dict``` \
    Root Mean Squared Error, uses MSE loss, but takes square root over final value. Parameters are the same as for the MSE loss.
  - ```KL -> dict``` \
    Kullback-Leibler Divergence. Parameters can be found in the 
    [pytorch documentation](https://pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) and the shared parameters.
  - ```SSIM -> dict``` \
    Structural Similarity Index Measure. Some parameters are listed below, 
    more info can be found in [the documentation](https://pypi.org/project/pytorch-msssim/)
    - ```data_range -> float``` \
      The normalization range of the data. For training on IVIM it should be 1.0.
    - ```size_average -> bool```\
      Whether or not to take the average over the batch dimension.
    - ```win_size -> int``` \
     The window size over which to compute the metric. Smallest stable option: 11. Note that this then requires a patch size of at least 11
    - ```channel -> int``` \
      Over how many channels the loss should be calculated. For IVIM training should be 1 
- ```loss -> string``` \
  Which loss metric to use during training. Options:
  - MSE, mean squared error, using mean reduction. Gives a single number
  - MSENoRed, mean squared error, without reduction applied, gives element wise MSE.
- ```ivim_masking -> bool``` \
  Whether to only apply the loss calculation only to those voxel exhibiting an IVIM signal.
- ```bval_masking -> bool``` \
  Whether to only apply the loss calculation to unpadded b values.
- ```loss_scaling -> dict``` \
  Which loss scalings are to be applied to the loss
  - ```ivim_scaling -> bool``` \
    Scales the loss by the fraction of the voxels in the batch exhibiting an IVIM signal. This way batches with a higher
      fraction of useful data take bigger learning steps.
  - ```bval_scaling -> bool``` \
    Scales the loss by the fraction of data in the batch that consists of padding. Similar logic to ```ivim_masking```
  - ```sequence_scaling -> bool``` \
    Scales the loss of each sequence by their length in comparison to the longest sequence. 
      This way each sequence should contribute equally to the loss, regardless of length
- ```steps_per_epoch -> int``` \
  How many batches are seen each epoch.
- ```patch_size -> int``` \
  Side length of the prediction patch. Without accounting for potential forward padding. For one-dimensional training, set to 1.
- ```forward_padding -> int``` \
  How much padding is present in the sampled patch. Should equal the sum of the ```forward_padding``` of each UNet component of the model.
- ```excl_dim -> int ``` \
  Dimension along which the image patches are taken (either 1, 2 or 3). null for 3d patches.
- ```parametermaps -> dict``` \
  Parameter for using parameter maps for supervised learning. null or empty to not use this option.
  - ```path -> string``` \
    Path to the location of the parametermaps.
  - ```parameter_loss_fraction -> float``` \
    Factor by which to scale the parameter loss
- ```intensity_weighted -> bool``` \
  Whether to use intensity weighting during training. Currently not working.
- ```sensitivity_weighted -> bool``` \
  Whether to use sensitivity weighting during training. Currently not working.
- ```sample_bvals -> list[int, int]``` \
  Whether to sample a random number of bvalues to use during training, rather than using full sequence.
  First entry indicates lower bound, second the upper bound.
- ```bval_norm -> float``` \
  The normalization factor used during the preprocessing for the b values.
- ```multi_channel -> bool``` \
  Whether to use single channel data, consisting of only the signal intensity, or multi channel data using the b values and cummulative intensity.

## Validation

- ```validation_steps -> int``` \
  Number of validation steps per epoch.
- ```patch_size -> int``` \
  Side length of prediction patch
- ```excl_dim -> int``` \
  Dimension along which to take the image patch, same functionality as the training parameter.
- ```batch_size -> int``` \
  Batch size of the validation set

## Experiment:

- ```target_folder -> string``` \
  Parent Directory where to save all the run information
- ```name -> string``` \
  Name of the directory
- ```save -> bool``` \
  Whether to save the run. If set to false nothing is saved. Used for debugging.
- ```seed -> int``` \
  Set a global seed, for reproducibility.
- ```device -> string``` \
  Which device to use for training. Options:
  - CPU
  - GPU

## WANDB
Parameters for weights and biases logging. Leave null or empty to disable logging.

- ```project_name -> string``` \
  Name of the project to log to.
- ```run_name -> string``` \
  Name of the run.