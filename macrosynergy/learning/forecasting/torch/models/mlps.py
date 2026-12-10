import torch
import torch.nn as nn

from sklearn.base import BaseEstimator

from macrosynergy.learning.forecasting.torch.modules import LongShortModule

import numbers

class MultiLayerPerceptron(nn.Module, BaseEstimator):
    r"""
    Multi-layer perceptron models in PyTorch.

    Parameters
    ----------
    n_inputs : int
        Number of input features. Must be at least 1.
    n_latent : Union[int, list[int]]
        Number of latent features in a single hidden layer or list specifying the size of
        each hidden layer.
    n_outputs : int
        Number of output variables. Must be at least 1.
    encoder_activation : str, optional
        Activation function for the encoder layers.
        Default is "tanh". Other options include "relu", "sigmoid", "gelu" and "silu".
    head_activation : str, optional
        Activation function for the head layers.
        Default is "identity" for no activation. Other options include "tanh", "relu",
        "softmax" and "sigmoid".
    fit_encoder_intercept : bool, optional
        Whether to fit intercepts in the encoder layers. Default is False.
    fit_head_intercept : bool, optional
        Whether to fit intercepts in the output head. Default is True.
    signal_modifier : nn.Module, optional
        Differentiable layer to convert the outputs of the head into a signal in accordance
        with an intended trading strategy. Default is None.
    head_rank : int, optional
        Number of neurons to project encoder outputs to before passing through the output
        layer. Default is None for no projection.
    dropout_p: float, optional
        Dropout probability for regularization. Default is 0 (no dropout).
        Must be between 0 and 0.5. 
    normalization : str, optional
        Type of normalization to apply after each linear layer in the encoder.
        Options are "layer" for layer normalization and  "batch" for batch normalization.
        Default is None. Batch normalization requires the 
        batch size to be greater than 1. 

    Notes
    -----
    A multi-layer perceptron is a feed-forward neural network that learns a (hopefully)
    optimal representation of the feature set for a prediction task, or for a collection
    of tasks. The intitial set is transformed into a new, "learnt", collection of features.
    This is the "first hidden layer" of the network. Each learnt feature is the composition
    of the linear combination of initial features and a non-linear activation function. 
    The choice of activation is currently "relu" (:math:`f(x) = \max(0, x)`), "tanh" 
    (:math:`f(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}`), or "sigmoid"
    (:math:`f(x) = \frac{1}{1 + e^{-x}}`). This new feature set can be further transformed
    in the same manner by creating a second hidden layer, and so on. 

    The part of the network that describes how the initial features are transformed into 
    the final features (before mapping to the outputs) is called the "encoder". The
    component that maps the final learnt features to the outputs is called the "projection head".
    When multiple outputs are being modelled, this is usually referred to as having a 
    "multi-head" architecture.

    Optionally, the outputs can be normalized to sum to one or so that the absolute values
    sum to one, or even with the latter constraint plus the additional constraint that
    the sum of outputs equals zero. This is useful for portfolio allocation tasks. 

    What's the advantage of a feedforward neural network over other models on tabular 
    datasets? Structure and customizability. 32 neurons in a hidden layer means that 32 features
    are being learnt. I can shrink these features towards priors, if I have any beliefs.
    I can regularize network outputs to encourage smoothness (temporal regularization)
    and consistency with known relationships (spatial regularization). I can customize
    loss functions to optimize economically informed losses rather than generic 
    distance metrics. I can penalize correlation against existing strategies, if so 
    desired. People often refer to neural network flexibility in the context of learning
    an arbitrarily complex function. While this is true, I would use the word "flexibility"
    to refer to the ability to customize architectures and loss functions to suit
    a particular problem.

    The model allows for dropout regularization, which regularizes a neural network
    by randomly "dropping out" (setting to zero) a fraction of the neurons during training.
    This prevents over-reliance on specific neurons and encourages the network to become
    robust to the design of the neural network architecture. 



    Future work
    -----------
    - Support for skip connections.
    """
    def __init__(
        self,
        n_inputs,
        n_latent,
        n_outputs,
        encoder_activation = "tanh",
        head_activation = "identity",
        fit_encoder_intercept = False,
        fit_head_intercept = True,
        signal_modifier = None,
        head_rank = None,
        dropout_p = 0,
        normalization = None,
    ):
        super().__init__()

        # Checks
        self._check_init_params(
            n_inputs=n_inputs,
            n_latent=n_latent,
            n_outputs=n_outputs,
            encoder_activation=encoder_activation,
            head_activation=head_activation,
            fit_encoder_intercept=fit_encoder_intercept,
            fit_head_intercept=fit_head_intercept,
            signal_modifier=signal_modifier,
            head_rank=head_rank,
            dropout_p=dropout_p,
            normalization=normalization,
        )

        # Attributes
        self.n_inputs = n_inputs
        if isinstance(n_latent, numbers.Integral):
            self.n_latent = [n_latent]
        else:
                self.n_latent = n_latent

        self.n_outputs = n_outputs
        self.encoder_activation = encoder_activation
        self.head_activation = head_activation
        self.fit_encoder_intercept = fit_encoder_intercept
        self.fit_head_intercept = fit_head_intercept
        self.signal_modifier = signal_modifier
        self.head_rank = head_rank
        self.dropout_p = dropout_p
        self.normalization = normalization

        self.activation_map = {
            "tanh": lambda: nn.Tanh(),
            "relu": lambda: nn.ReLU(inplace=True),
            "gelu": lambda: nn.GELU(),
            "silu": lambda: nn.SiLU(inplace=True),
            "softmax": lambda: nn.Softmax(),
            "sigmoid": lambda: nn.Sigmoid(),
            "identity": lambda: nn.Identity(),
        }

        # Encoder
        self.encoder = self._build_encoder(self.n_inputs, self.n_latent, self.encoder_activation, self.fit_encoder_intercept, self.dropout_p, self.normalization)

        # Projection head
        self.head = self._build_head(self.n_latent[-1], self.n_outputs, self.head_activation, self.fit_head_intercept, self.signal_modifier, self.head_rank)

    def forward(self, x):
        """
        Forward pass through the network.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, n_inputs).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, n_outputs).
        """
        latent = self.encoder(x)
        output = self.head(latent)

        return output

    def forward_with_latents(self, x, pre_activation = False):
        """
        Forward pass through the network, returning latent representations in addition
        to the final output.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, n_inputs).
        pre_activation : bool, optional
            If True, return the latent representations before the activation function is applied.

        Returns
        -------
        Tuple[torch.Tensor, List[torch.Tensor]]
            Tuple containing the final output tensor and a list of latent representations after each activation.
        """
        latents = []
        act = type(self.activation_map[self.encoder_activation]())
        h = x
        for module in self.encoder:
            if pre_activation and isinstance(module, act):
                latents.append(h)          # input to the activation
            h = module(h)
            if not pre_activation and isinstance(module, act):
                latents.append(h)     

        return self.head(h), latents

    def _build_encoder(self, n_inputs, n_latent, encoder_activation, fit_encoder_intercept, dropout_p, normalization):
        # Identify encoder activation
        activation_func = self.activation_map[encoder_activation]
        # Build encoder
        encoder_modules = [nn.Linear(n_inputs, n_latent[0], bias = fit_encoder_intercept)]
        if normalization is not None:
            if normalization == "batch":
                encoder_modules.append(nn.BatchNorm1d(n_latent[0]))
            elif normalization == "layer":
                encoder_modules.append(nn.LayerNorm(n_latent[0]))
        encoder_modules.append(activation_func())
        if isinstance(dropout_p, numbers.Real):
            encoder_modules.append(nn.Dropout(p=dropout_p))
        else:
            encoder_modules.append(nn.Dropout(p=dropout_p[0]))
        if len(n_latent) > 1:
            for layer_idx in range(1, len(n_latent)):
                encoder_modules.append(
                    nn.Linear(n_latent[layer_idx - 1], n_latent[layer_idx], bias = fit_encoder_intercept)
                )
                if normalization is not None:
                    if normalization == "batch":
                        encoder_modules.append(nn.BatchNorm1d(n_latent[layer_idx]))
                    elif normalization == "layer":
                        encoder_modules.append(nn.LayerNorm(n_latent[layer_idx]))
                encoder_modules.append(activation_func())
                if isinstance(dropout_p, numbers.Real):
                    encoder_modules.append(nn.Dropout(p=dropout_p* 2))
                else:
                    encoder_modules.append(nn.Dropout(p=dropout_p[layer_idx]))
        
        return nn.Sequential(*encoder_modules)
    
    def _build_head(self, n_latent, n_outputs, head_activation, fit_head_intercept, signal_modifier, head_rank):
        if signal_modifier is not None:
            if head_rank is not None:
                head = nn.Sequential(
                    nn.Linear(n_latent, head_rank, bias = fit_head_intercept),
                    nn.Linear(head_rank, n_outputs, bias = fit_head_intercept),
                    self.activation_map[head_activation](),
                    signal_modifier
                )
            else:
                head = nn.Sequential(
                    nn.Linear(n_latent, n_outputs, bias = fit_head_intercept),
                    self.activation_map[head_activation](),
                    signal_modifier
                )
        else:
            if head_rank is not None:
                head = nn.Sequential(
                    nn.Linear(n_latent, head_rank, bias = fit_head_intercept),
                    nn.Linear(head_rank, n_outputs, bias = fit_head_intercept),
                    self.activation_map[head_activation]()
                )
            else:
                head = nn.Sequential(
                    nn.Linear(n_latent, n_outputs, bias = fit_head_intercept),
                    self.activation_map[head_activation]()
                )
            
        return head

    def _check_init_params(
        self,
        n_inputs,
        n_latent,
        n_outputs,
        encoder_activation,
        head_activation,
        fit_encoder_intercept,
        fit_head_intercept,
        signal_modifier,
        head_rank,
        dropout_p,
        normalization,
    ):
        # n_inputs
        if not isinstance(n_inputs, numbers.Integral):
            raise TypeError("n_inputs must be an integer.")
        if n_inputs < 1:
            raise ValueError("n_inputs must be at least 1.")
        # n_latent
        if not isinstance(n_latent, numbers.Integral):
            if not isinstance(n_latent, list):
                raise TypeError("n_latent must be either an integer or a list of integers.")
            if not all(isinstance(x, numbers.Integral) for x in n_latent):
                raise TypeError("When n_latent is a list, all elements must be integers.")
            if len(n_latent) <= 1:
                raise ValueError("When n_latent is a list, it must contain more than one element.")
            if not all(x >= 1 for x in n_latent):
                raise ValueError("When n_latent is a list, all elements must be at least 1.")
        else:
            if n_latent < 1:
                raise ValueError("When n_latent is an integer, it must be at least 1.")
        # n_outputs
        if not isinstance(n_outputs, numbers.Integral):
            raise TypeError("n_outputs must be an integer.")
        if n_outputs < 1:
            raise ValueError("n_outputs must be at least 1.")
        # encoder_activation
        if not isinstance(encoder_activation, str):
            raise TypeError("encoder_activation must be a string.")
        if encoder_activation not in {"tanh", "relu", "sigmoid", "silu", "gelu"}:
            raise ValueError(
                "encoder_activation must be one of 'tanh', 'relu', 'sigmoid', 'silu', or 'gelu'."
            )
        # head_activation
        if not isinstance(head_activation, str):
            raise TypeError("head_activation must be a string.")
        if head_activation not in {"tanh", "relu", "sigmoid", "identity", "softmax"}:
            raise ValueError(
                "head_activation must be one of 'tanh', 'relu', 'sigmoid', 'softmax', or 'identity'."
            )
        # fit_encoder_intercept
        if not isinstance(fit_encoder_intercept, bool):
            raise TypeError("fit_encoder_intercept must be a boolean.")
        # fit_head_intercept
        if not isinstance(fit_head_intercept, bool):
            raise TypeError("fit_head_intercept must be a boolean.")
        # signal_modifier
        if signal_modifier is not None:
            if not isinstance(signal_modifier, nn.Module):
                raise TypeError("signal_modifier must be a PyTorch nn.Module.")
        # head_rank
        if head_rank is not None:
            if not isinstance(head_rank, numbers.Integral):
                raise TypeError("head_rank must be an integer.")
            if head_rank < 1:
                raise ValueError("head_rank must be at least 1.")
            if head_rank >= n_outputs:
                raise ValueError("head_rank must be less than n_outputs.")
        # dropout_p
        if not isinstance(dropout_p, (numbers.Real, list)):
            raise TypeError("dropout_p must be a real number or a list.")
        if isinstance(dropout_p, numbers.Real):
            if not (0 <= dropout_p < 1):
                raise ValueError("dropout_p must be between 0 and 1.")
        else:
            if len(dropout_p) == 0:
                raise ValueError("dropout_p list cannot be empty.")
            if type(n_latent) is not list:
                raise ValueError("dropout_p can only be a list if n_latent is a list.")
            if len(dropout_p) != len(n_latent):
                raise ValueError("dropout_p list must have the same length as n_latent list.")
            for p in dropout_p:
                if not isinstance(p, numbers.Real):
                    raise TypeError("All elements of dropout_p list must be real numbers.")
                if not (0 <= p < 1):
                    raise ValueError("All elements of dropout_p list must be between 0 and 1.")
                
        # normalization
        if normalization is not None:
            if not isinstance(normalization, str):
                raise TypeError("normalization must be a string.")
            if normalization not in {"layer", "batch"}:
                raise ValueError("normalization must be one of 'layer' or 'batch'")
        
if __name__=="__main__":
    print("========================================")
    print("MLP: 5-[64,32,16]-1 structure, silu activation, softmax output")
    model = MultiLayerPerceptron(
        n_inputs=5,
        n_latent = [64,32,16],
        n_outputs=1,
        encoder_activation="silu",
        normalization="batch",
        head_activation="softmax",
        dropout_p=0.1,
    )
    print(model)
    print(model(torch.randn(16, 5)))
    print("========================================")
