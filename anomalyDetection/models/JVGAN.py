"""
JVGAN: Joint Variational Generative Adversarial Network for Anomaly Detection

This module implements the JointVAE and JVGAN architectures for image-based anomaly
detection. The model combines:
- Joint VAE: Disentangles latent space into continuous (Gaussian) and discrete 
  (categorical) components for richer representation learning
- GAN: Adds adversarial training via a discriminator for sharper reconstructions

Architecture Overview:
- Encoder: CNN backbone that extracts features and produces latent distributions
- Latent Space: Combines continuous Gaussian variables with discrete categorical codes
- Decoder: CNN transpose backbone that reconstructs images from latent codes
- Discriminator (JVGAN only): Adversarially trained to distinguish real vs reconstructed

Key Design Decisions:
- Dual latent space: Continuous variables capture smooth variations (e.g., position, size),
  while categorical codes capture discrete modes (e.g., object type, style)
- Gumbel-Softmax: Enables gradient-based training of discrete variables
- Progressive capacity increase: Prevents posterior collapse during training
- MC Dropout support: Enables uncertainty estimation for anomaly detection

Usage:
    model = JointVAE(in_channels=1, latent_dim=10, categorical_dim=10, height=64, width=64)
    recon, input, q, mu, log_var = model(input_batch)
    anomaly_scores = model.compute_anomaly_score(test_data, n_mc_samples=100)
"""

import torch
import numpy as np
import os
from .models import BaseVAE
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from typing import Optional, Dict, Tuple, List
from torch import Tensor


class JointVAE(BaseVAE):
    """
    Joint Variational Autoencoder (JointVAE) for disentangled representation learning.
    
    JointVAE learns a latent space with two components:
    1. Continuous latent variables (Gaussian): Capture smooth variations in data
    2. Discrete latent variables (Categorical via Gumbel-Softmax): Capture discrete modes
    
    This disentanglement is particularly useful for anomaly detection:
    - The model learns to represent normal patterns in a structured latent space
    - Anomalies map poorly to this structured space, resulting in high reconstruction error
    - The dual representation captures both continuous and discrete aspects of normality
    
    Key Features:
    - Progressive capacity increase prevents posterior collapse
    - Temperature annealing for Gumbel-Softmax improves training stability
    - Built-in support for Monte Carlo sampling for uncertainty estimation
    
    Attributes:
        latent_dim (int): Dimension of continuous Gaussian latent space
        categorical_dim (int): Number of categories for discrete latent variable
        height, width (int): Input image dimensions
        temp (float): Current Gumbel-Softmax temperature
        encoder (nn.Sequential): CNN encoder network
        decoder (nn.Sequential): CNN decoder network
    """
    
    # Class variable to track training iterations for capacity scheduling
    num_iter = 1

    def __init__(self,
                 in_channels: int,
                 latent_dim: int,
                 categorical_dim: int,
                 height: int,
                 width: int,
                 latent_min_capacity: float = 0.,
                 latent_max_capacity: float = 25.,
                 latent_gamma: float = 30.,
                 latent_num_iter: int = 25000,
                 categorical_min_capacity: float = 0.,
                 categorical_max_capacity: float = 25.,
                 categorical_gamma: float = 30.,
                 categorical_num_iter: int = 25000,
                 hidden_dims: List = None,
                 temperature: float = 0.5,
                 anneal_rate: float = 3e-5,
                 anneal_interval: int = 100,  # every 100 batches
                 alpha: float = 30.,
                 **kwargs) -> None:
        """
        Initialize the JointVAE model.
        
        Args:
            in_channels (int): Number of input image channels (1 for grayscale, 3 for RGB)
            latent_dim (int): Dimension of continuous Gaussian latent space
            categorical_dim (int): Number of categories for discrete latent variable
            height (int): Input image height
            width (int): Input image width
            latent_min_capacity (float): Starting capacity for continuous KL (default: 0)
            latent_max_capacity (float): Maximum capacity for continuous KL (default: 25)
            latent_gamma (float): Weight for continuous capacity loss (default: 30)
            latent_num_iter (int): Iterations to reach max continuous capacity (default: 25000)
            categorical_min_capacity (float): Starting capacity for discrete KL (default: 0)
            categorical_max_capacity (float): Maximum capacity for discrete KL (default: 25)
            categorical_gamma (float): Weight for discrete capacity loss (default: 30)
            categorical_num_iter (int): Iterations to reach max discrete capacity (default: 25000)
            hidden_dims (List): CNN hidden dimensions (default: [32, 64, 128, 256, 512])
            temperature (float): Initial Gumbel-Softmax temperature (default: 0.5)
            anneal_rate (float): Temperature annealing rate (default: 3e-5)
            anneal_interval (int): Batches between temperature updates (default: 100)
            alpha (float): Weight for reconstruction loss (default: 30)
        """
        super(JointVAE, self).__init__()

        # Store input dimensions for decoder output sizing
        self.height = height
        self.width = width
        self.latent_dim = latent_dim
        self.categorical_dim = categorical_dim
        
        # Gumbel-Softmax temperature parameters
        # Temperature controls the "sharpness" of discrete sampling:
        # - High temp: Softer, more continuous sampling (easier optimization)
        # - Low temp: Sharper, more discrete sampling (better discrete representation)
        self.temp = temperature
        self.min_temp = temperature
        self.anneal_rate = anneal_rate
        self.anneal_interval = anneal_interval
        
        # Reconstruction loss weight
        self.alpha = alpha

        # Capacity scheduling parameters for KL divergence
        # Progressive capacity prevents posterior collapse by gradually allowing
        # more information in the latent space
        self.cont_min = latent_min_capacity
        self.cont_max = latent_max_capacity
        self.disc_min = categorical_min_capacity
        self.disc_max = categorical_max_capacity
        self.cont_gamma = latent_gamma
        self.disc_gamma = categorical_gamma
        self.cont_iter = latent_num_iter
        self.disc_iter = categorical_num_iter

        # Save original input channels for decoder output
        self.original_in_channels = in_channels

        modules = []
        if hidden_dims is None:
            # Default progressive channel expansion:
            # 32 → 64 → 128 → 256 → 512
            # Each layer doubles channels while halving spatial dimensions
            hidden_dims = [32, 64, 128, 256, 512]

        # =============================================================================
        # BUILD ENCODER
        # =============================================================================
        # CNN encoder with progressive downsampling
        # Each block: Conv2d (stride=2) → BatchNorm → LeakyReLU
        # Spatial dimensions halve at each layer due to stride=2
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU())
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)
        
        # Calculate flattened size dynamically based on input dimensions
        # This ensures the model works for any input size
        with torch.no_grad():
            dummy_input = torch.randn(1, self.original_in_channels, self.height, self.width)
            dummy_output = self.encoder(dummy_input)
            self.flattened_size = dummy_output.view(1, -1).size(1)
            self.encoder_output_shape = dummy_output.shape[1:]  # (C, H, W)
        
        # =============================================================================
        # LATENT SPACE PROJECTIONS
        # =============================================================================
        # Continuous latent: Gaussian with learned mean (mu) and variance (log_var)
        self.fc_mu = nn.Linear(self.flattened_size, self.latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, self.latent_dim)
        # Discrete latent: Categorical with learned logits
        self.fc_z = nn.Linear(self.flattened_size, self.categorical_dim)

        # =============================================================================
        # BUILD DECODER
        # =============================================================================
        modules = []

        # Project latent code back to spatial feature map
        self.decoder_input = nn.Linear(self.latent_dim + self.categorical_dim,
                                       self.flattened_size)

        # Reverse the hidden dims for decoder (upsampling path)
        hidden_dims.reverse()

        # CNN decoder with progressive upsampling
        # Each block: ConvTranspose2d (stride=2) → BatchNorm → LeakyReLU
        # Spatial dimensions double at each layer
        for i in range(len(hidden_dims) - 1):
            modules.append(
                nn.Sequential(
                    nn.ConvTranspose2d(hidden_dims[i],
                                       hidden_dims[i + 1],
                                       kernel_size=3,
                                       stride = 2,
                                       padding=1,
                                       output_padding=1),
                    nn.BatchNorm2d(hidden_dims[i + 1]),
                    nn.LeakyReLU())
            )



        self.decoder = nn.Sequential(*modules)

        # Final layer projects back to input channels
        # Uses Tanh activation for output in [-1, 1] range (assumes normalized input)
        self.final_layer = nn.Sequential(
                            nn.ConvTranspose2d(hidden_dims[-1],
                                               hidden_dims[-1],
                                               kernel_size=3,
                                               stride=2,
                                               padding=1,
                                               output_padding=1),
                            nn.BatchNorm2d(hidden_dims[-1]),
                            nn.LeakyReLU(),
                            nn.Conv2d(hidden_dims[-1], out_channels=self.original_in_channels,
                                      kernel_size=3, padding=1),
                            nn.Tanh())
        
        # Prior distribution for categorical sampling (uniform)
        self.sampling_dist = torch.distributions.OneHotCategorical(1. / categorical_dim * torch.ones((self.categorical_dim, 1)))

    def encode(self, input: Tensor) -> List[Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent code parameters.
        
        Args:
            input (Tensor): Input tensor [B x C x H x W]
        
        Returns:
            List[Tensor]: [mu, log_var, z] where:
                - mu: Mean of continuous Gaussian [B x latent_dim]
                - log_var: Log variance of continuous Gaussian [B x latent_dim]
                - z: Categorical logits [B x categorical_dim]
        """
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        
        # Discrete latent: Categorical logits
        z = self.fc_z(result)
        z = z.view(-1, self.categorical_dim)
        return [mu, log_var, z]

    def decode(self, z: Tensor) -> Tensor:
        """
        Maps the given latent codes onto the image space.
        
        Args:
            z (Tensor): Combined latent code [B x (latent_dim + categorical_dim)]
        
        Returns:
            Tensor: Reconstructed image [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, *self.encoder_output_shape)
        result = self.decoder(result)
        result = self.final_layer(result)
        # Interpolate to match exact input size (handles any dimension mismatches)
        result = F.interpolate(result, size=(self.height, self.width), mode='bilinear', align_corners=False)
        return result

    def reparameterize(self,
                       mu: Tensor,
                       log_var: Tensor,
                       q: Tensor,
                       eps: float = 1e-7) -> Tensor:
        """
        Reparameterization for both continuous and discrete latent variables.
        
        For continuous (Gaussian): z = mu + std * epsilon, where epsilon ~ N(0,1)
        For discrete (Categorical): Gumbel-Softmax trick for differentiable sampling
        
        Args:
            mu (Tensor): Mean of the latent Gaussian [B x latent_dim]
            log_var (Tensor): Log variance of the latent Gaussian [B x latent_dim]
            q (Tensor): Categorical latent logits [B x categorical_dim]
            eps (float): Small constant for numerical stability
        
        Returns:
            Tensor: Combined reparameterized latent code [B x (latent_dim + categorical_dim)]
        """

        # Continuous reparameterization: z = mu + std * epsilon
        std = torch.exp(0.5 * log_var)
        e = torch.randn_like(std)
        z = e * std + mu

        # Discrete reparameterization: Gumbel-Softmax
        # Sample from Gumbel distribution
        u = torch.rand_like(q)
        g = - torch.log(- torch.log(u + eps) + eps)

        # Gumbel-Softmax: Differentiable approximation to categorical sampling
        # Lower temperature → sharper (more discrete) samples
        s = F.softmax((q + g) / self.temp, dim=-1)
        s = s.view(-1, self.categorical_dim)

        # Concatenate continuous and discrete latent codes
        return torch.cat([z, s], dim=1)

    def mc_dropout(self,
                   mu: Tensor,
                   log_var: Tensor,
                   q: Tensor,
                   n: int = 100,
                   eps: float = 1e-7) -> Tensor:
        """
        Monte Carlo sampling: generates n distinct decoder inputs by repeating
        the reparameterization process n times.
        
        This is useful for uncertainty estimation in anomaly detection:
        - Normal samples should have consistent reconstructions across samples
        - Anomalies may show high variance across samples
        
        Args:
            mu (Tensor): Mean of the latent Gaussian [B x latent_dim]
            log_var (Tensor): Log variance of the latent Gaussian [B x latent_dim]
            q (Tensor): Categorical latent codes [B x categorical_dim]
            n (int): Number of Monte Carlo samples
            eps (float): Small constant for numerical stability
        
        Returns:
            Tensor: [n x B x (latent_dim + categorical_dim)] - n samples for each input
        """
        batch_size = mu.size(0)
        std = torch.exp(0.5 * log_var)
        
        samples = []
        for _ in range(n):
            # Continuous: Gaussian reparameterization
            e = torch.randn_like(std)
            z = e * std + mu
            
            # Categorical: Gumbel-Softmax reparameterization
            u = torch.rand_like(q)
            g = -torch.log(-torch.log(u + eps) + eps)
            s = F.softmax((q + g) / self.temp, dim=-1)
            s = s.view(-1, self.categorical_dim)
            
            # Concatenate continuous and categorical
            sample = torch.cat([z, s], dim=1)
            samples.append(sample)
        
        # Stack to [n x B x (latent_dim + categorical_dim)]
        return torch.stack(samples, dim=0)

    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        """
        Forward pass through the JointVAE.
        
        Args:
            input (Tensor): Input image [B x C x H x W]
        
        Returns:
            List[Tensor]: [reconstruction, input, q, mu, log_var] for loss computation
        """
        mu, log_var, q = self.encode(input)
        z = self.reparameterize(mu, log_var, q)
        return [self.decode(z), input, q, mu, log_var]

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the JointVAE loss function.
        
        Loss = alpha * reconstruction_loss + KL_capacity_loss
        
        Where capacity_loss encourages the model to use progressively more
        of the latent space capacity over training (prevents posterior collapse).
        
        KL(N(mu, sigma), N(0, 1)) = log(1/sigma) + (sigma^2 + mu^2)/2 - 1/2
        
        Args:
            *args: [reconstruction, input, q, mu, log_var] from forward pass
            **kwargs: Must include 'M_N' (minibatch weight) and 'batch_idx'
        
        Returns:
            dict: {'loss': total_loss, 'Reconstruction_Loss': recon_loss, 
                   'Capacity_Loss': capacity_loss}
        """
        recons = args[0]
        input = args[1]
        q = args[2]
        mu = args[3]
        log_var = args[4]

        # Convert categorical logits to probabilities
        q_p = F.softmax(q, dim=-1)


        kld_weight = kwargs['M_N']  # Account for the minibatch samples from the dataset
        batch_idx = kwargs['batch_idx']

        # Anneal the temperature at regular intervals for Gumbel-Softmax
        # Lower temperature → more discrete sampling → better disentanglement
        if batch_idx % self.anneal_interval == 0 and self.training:
            self.temp = np.maximum(self.temp * np.exp(- self.anneal_rate * batch_idx),
                                   self.min_temp)

        # Reconstruction loss (MSE)
        recons_loss = F.mse_loss(recons, input, reduction='mean')

        # =============================================================================
        # DISCRETE KL DIVERGENCE WITH CAPACITY CONSTRAINT
        # =============================================================================
        # Progressive capacity allows the model to gradually use more discrete codes
        disc_curr = (self.disc_max - self.disc_min) * \
                    self.num_iter / float(self.disc_iter) + self.disc_min
        disc_curr = min(disc_curr, np.log(self.categorical_dim))

        # KL divergence between gumbel-softmax distribution and uniform prior
        eps = 1e-7

        # Entropy of the logits
        h1 = q_p * torch.log(q_p + eps)
        # Cross entropy with the categorical distribution
        h2 = q_p * np.log(1. / self.categorical_dim + eps)
        kld_disc_loss = torch.mean(torch.sum(h1 - h2, dim=1), dim=0)

        # =============================================================================
        # CONTINUOUS KL DIVERGENCE WITH CAPACITY CONSTRAINT
        # =============================================================================
        # Progressive capacity allows the model to gradually use more Gaussian variance
        cont_curr = (self.cont_max - self.cont_min) * \
                    self.num_iter / float(self.cont_iter) + self.cont_min
        cont_curr = min(cont_curr, self.cont_max)

        # KL divergence of Gaussian posterior from standard Gaussian prior
        kld_cont_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(),
                                                    dim=1),
                                   dim=0)
        
        # Capacity loss: penalize deviation from current capacity target
        capacity_loss = self.disc_gamma * torch.abs(disc_curr - kld_disc_loss) + \
                        self.cont_gamma * torch.abs(cont_curr - kld_cont_loss)
        
        # Total loss
        loss = self.alpha * recons_loss + kld_weight * capacity_loss

        if self.training:
            self.num_iter += 1
        return {'loss': loss, 'Reconstruction_Loss': recons_loss, 'Capacity_Loss': capacity_loss}

    def sample(self,
               num_samples: int,
               current_device: int, **kwargs) -> Tensor:
        """
        Samples from the latent space and returns generated images.
        
        Args:
            num_samples (int): Number of samples to generate
            current_device (int): Device to run on
        
        Returns:
            Tensor: Generated images [num_samples x C x H x W]
        """
        # Sample continuous latent from standard Gaussian [S x D]
        z = torch.randn(num_samples,
                        self.latent_dim)

        # Sample discrete latent from uniform categorical
        M = num_samples
        np_y = np.zeros((M, self.categorical_dim), dtype=np.float32)
        np_y[range(M), np.random.choice(self.categorical_dim, M)] = 1
        np_y = np.reshape(np_y, [M, self.categorical_dim])
        q = torch.from_numpy(np_y)

        # Combine and decode
        z = torch.cat([z, q], dim=1).to(current_device)
        samples = self.decode(z)
        return samples

    def generate(self, x: Tensor, **kwargs) -> Tensor:
        """
        Given an input image x, returns the reconstructed image.
        
        Args:
            x (Tensor): Input image [B x C x H x W]
        
        Returns:
            Tensor: Reconstructed image [B x C x H x W]
        """

        return self.forward(x)[0]

    def fit(self,
            train_loader: DataLoader,
            val_loader: Optional[DataLoader] = None,
            epochs: int = 100,
            lr: float = 1e-3,
            device: Optional[str] = None,
            save_path: Optional[str] = None,
            save_best: bool = True,
            verbose: bool = True) -> Dict[str, list]:
        """
        Train the JointVAE model.
        
        Args:
            train_loader (DataLoader): DataLoader for training data
            val_loader (Optional[DataLoader]): DataLoader for validation data
            epochs (int): Number of training epochs
            lr (float): Learning rate
            device (Optional[str]): Device to train on ('cuda' or 'cpu')
            save_path (Optional[str]): Path to save the best model
            save_best (bool): If True, save the model with best validation loss
            verbose (bool): If True, print training progress
        
        Returns:
            Dict[str, list]: Training history with losses
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        
        history = {
            'train_loss': [],
            'train_recon_loss': [],
            'train_capacity_loss': [],
            'val_loss': [],
            'val_recon_loss': [],
            'val_capacity_loss': []
        }
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training phase
            self.train()
            train_loss = 0.0
            train_recon_loss = 0.0
            train_capacity_loss = 0.0
            
            for batch_idx, (data, _) in enumerate(train_loader):
                data = data.to(device)
                optimizer.zero_grad()
                
                results = self.forward(data)
                loss_dict = self.loss_function(
                    *results,
                    M_N=len(data) / len(train_loader.dataset),
                    batch_idx=batch_idx
                )
                
                loss = loss_dict['loss']
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                train_recon_loss += loss_dict['Reconstruction_Loss'].item()
                train_capacity_loss += loss_dict['Capacity_Loss'].item()
            
            # Average training losses
            n_batches = len(train_loader)
            train_loss /= n_batches
            train_recon_loss /= n_batches
            train_capacity_loss /= n_batches
            
            history['train_loss'].append(train_loss)
            history['train_recon_loss'].append(train_recon_loss)
            history['train_capacity_loss'].append(train_capacity_loss)
            
            # Validation phase
            if val_loader is not None:
                val_loss, val_recon_loss, val_capacity_loss = self.evaluate(val_loader, device)
                history['val_loss'].append(val_loss)
                history['val_recon_loss'].append(val_recon_loss)
                history['val_capacity_loss'].append(val_capacity_loss)
                
                # Save best model
                if save_best and save_path and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_model(save_path)
                    if verbose:
                        print(f"  -> Saved best model (val_loss: {val_loss:.4f})")
            
            if verbose:
                msg = f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f}"
                if val_loader is not None:
                    msg += f" | Val Loss: {history['val_loss'][-1]:.4f}"
                print(msg)
        
        # Save final model if no validation or not saving best
        if save_path and (val_loader is None or not save_best):
            self.save_model(save_path)
        
        return history

    def evaluate(self,
                 data_loader: DataLoader,
                 device: Optional[str] = None) -> Tuple[float, float, float]:
        """
        Evaluate the model on a dataset.
        
        Args:
            data_loader (DataLoader): DataLoader for evaluation data
            device (Optional[str]): Device to evaluate on
        
        Returns:
            Tuple[float, float, float]: (total_loss, reconstruction_loss, capacity_loss)
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        self.to(device)
        self.eval()
        
        total_loss = 0.0
        total_recon_loss = 0.0
        total_capacity_loss = 0.0
        
        with torch.no_grad():
            for batch_idx, (data, _) in enumerate(data_loader):
                data = data.to(device)
                results = self.forward(data)
                loss_dict = self.loss_function(
                    *results,
                    M_N=len(data) / len(data_loader.dataset),
                    batch_idx=batch_idx
                )
                
                total_loss += loss_dict['loss'].item()
                total_recon_loss += loss_dict['Reconstruction_Loss'].item()
                total_capacity_loss += loss_dict['Capacity_Loss'].item()
        
        n_batches = len(data_loader)
        return (total_loss / n_batches,
                total_recon_loss / n_batches,
                total_capacity_loss / n_batches)

    def predict(self,
                data: Tensor,
                model_path: Optional[str] = None,
                device: Optional[str] = None,
                n_mc_samples: int = 1) -> Dict[str, Tensor]:
        """
        Run inference on input data with optional Monte Carlo sampling.
        
        Args:
            data (Tensor): Input tensor [B x C x H x W]
            model_path (Optional[str]): Path to load model weights
            device (Optional[str]): Device to run inference on
            n_mc_samples (int): Number of MC samples for uncertainty estimation
                               If 1, returns single reconstruction
                               If >1, returns mean and std across samples
        
        Returns:
            Dict[str, Tensor]: Dictionary containing:
                - 'reconstruction': Reconstructed output [B x C x H x W]
                - 'mu': Latent mean [B x latent_dim]
                - 'log_var': Latent log variance [B x latent_dim]
                - 'q': Categorical logits [B x categorical_dim]
                - 'z': Combined latent code [B x (latent_dim + categorical_dim)]
                If n_mc_samples > 1, also includes:
                - 'reconstruction_mean': Mean reconstruction across MC samples
                - 'reconstruction_std': Std of reconstructions (uncertainty)
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # Load model if path provided
        if model_path is not None:
            self.load_model(model_path, device)
        
        self.to(device)
        self.eval()
        
        data = data.to(device)
        
        with torch.no_grad():
            # Encode
            mu, log_var, q = self.encode(data)
            
            if n_mc_samples == 1:
                # Single sample
                z = self.reparameterize(mu, log_var, q)
                reconstruction = self.decode(z)
                
                return {
                    'reconstruction': reconstruction,
                    'mu': mu,
                    'log_var': log_var,
                    'q': q,
                    'z': z
                }
            else:
                # Monte Carlo sampling for uncertainty estimation
                mc_samples = self.mc_dropout(mu, log_var, q, n=n_mc_samples)
                
                # Decode all samples
                reconstructions = []
                for i in range(n_mc_samples):
                    recon = self.decode(mc_samples[i])
                    reconstructions.append(recon)
                
                reconstructions = torch.stack(reconstructions, dim=0)  # [n x B x C x H x W]
                
                # Compute mean and std across MC samples
                recon_mean = reconstructions.mean(dim=0)  # [B x C x H x W]
                recon_std = reconstructions.std(dim=0)    # [B x C x H x W]
                
                # Use mean for the single z
                z = self.reparameterize(mu, log_var, q)
                
                return {
                    'reconstruction': self.decode(z),
                    'reconstruction_mean': recon_mean,
                    'reconstruction_std': recon_std,
                    'mu': mu,
                    'log_var': log_var,
                    'q': q,
                    'z': z
                }

    def compute_anomaly_score(self,
                              data: Tensor,
                              model_path: Optional[str] = None,
                              device: Optional[str] = None,
                              n_mc_samples: int = 100) -> Dict[str, Tensor]:
        """
        Compute anomaly scores using reconstruction error and uncertainty.
        
        Anomaly score combines:
        - Reconstruction error: Anomalies should have high reconstruction error
        - Uncertainty: Anomalies may show high variance across MC samples
        
        Args:
            data (Tensor): Input tensor [B x C x H x W]
            model_path (Optional[str]): Path to load model weights
            device (Optional[str]): Device to run on
            n_mc_samples (int): Number of MC samples for uncertainty estimation
        
        Returns:
            Dict[str, Tensor]: Dictionary containing:
                - 'reconstruction_error': Per-sample MSE [B]
                - 'uncertainty': Per-sample uncertainty (mean std) [B]
                - 'anomaly_score': Combined score [B]
        """
        results = self.predict(data, model_path, device, n_mc_samples)
        
        # Reconstruction error (MSE per sample)
        recon_error = F.mse_loss(
            results['reconstruction_mean'], 
            data.to(results['reconstruction_mean'].device),
            reduction='none'
        ).mean(dim=[1, 2, 3])  # [B]
        
        # Uncertainty (mean std per sample)
        uncertainty = results['reconstruction_std'].mean(dim=[1, 2, 3])  # [B]
        
        # Combined anomaly score
        anomaly_score = recon_error + uncertainty
        
        # Handle NaNs in scores
        if torch.isnan(anomaly_score).any():
            anomaly_score = torch.nan_to_num(anomaly_score, nan=0.0)
            recon_error = torch.nan_to_num(recon_error, nan=0.0)
            uncertainty = torch.nan_to_num(uncertainty, nan=0.0)

        return {
            'reconstruction_error': recon_error,
            'uncertainty': uncertainty,
            'anomaly_score': anomaly_score
        }

    def save_model(self, path: str) -> None:
        """
        Save model weights to disk.
        
        Args:
            path (str): Path to save the model
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.state_dict(),
            'num_iter': self.num_iter,
            'temp': self.temp
        }, path)

    def load_model(self, path: str, device: Optional[str] = None) -> None:
        """
        Load model weights from disk.
        
        Args:
            path (str): Path to the saved model
            device (Optional[str]): Device to load the model to
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.num_iter = checkpoint.get('num_iter', 1)
        self.temp = checkpoint.get('temp', self.min_temp)
        self.to(device)


class Discriminator(nn.Module):
    """
    CNN Discriminator for adversarial training in JVGAN.
    
    The discriminator learns to distinguish real images from reconstructed images.
    This adversarial signal encourages the generator (VAE decoder) to produce
    sharper, more realistic reconstructions.
    
    Architecture:
    - Progressive downsampling with strided convolutions
    - LeakyReLU activations for stable GAN training
    - BatchNorm for training stability
    - Sigmoid output for real/fake probability
    
    Attributes:
        net (nn.Sequential): CNN discriminator network
    """
    
    def __init__(self, in_channels=1):
        """
        Initialize the Discriminator.
        
        Args:
            in_channels (int): Number of input image channels (default: 1 for grayscale)
        """
        super(Discriminator, self).__init__()
        
        # Progressive downsampling: 64 → 32 → 16 → 8 → 4
        self.net = nn.Sequential(
            # Layer 1: 64x64 → 32x32
            nn.Conv2d(in_channels, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),  # LeakyReLU prevents dead neurons
            
            # Layer 2: 32x32 → 16x16
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 3: 16x16 → 8x8
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Layer 4: 8x8 → 4x4
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # Output layer: Flatten and project to single probability
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
            nn.Sigmoid()  # Output in [0, 1] for binary classification
        )

    def forward(self, x):
        """
        Forward pass through the discriminator.
        
        Args:
            x (Tensor): Input image [B x C x H x W]
        
        Returns:
            Tensor: Real/fake probability [B]
        """
        return self.net(x).view(-1, 1).squeeze(1)


class JVGAN(JointVAE):
    """
    JVGAN: Joint VAE-GAN for Anomaly Detection.
    
    Combines JointVAE with a Discriminator for adversarial training.
    The discriminator provides an additional training signal that encourages
    sharper reconstructions, which can improve anomaly detection by making
    the difference between normal and anomalous reconstructions more pronounced.
    
    For anomaly detection:
    - Train on normal data with combined VAE and GAN losses
    - At inference, anomalies produce poorer reconstructions (higher error)
    - The discriminator score can also be used as an anomaly signal
    
    Inherits all methods from JointVAE, adding:
    - discriminator: CNN network for adversarial training
    - discriminate: Method to get discriminator scores
    """
    
    def __init__(self, *args, **kwargs):
        """
        Initialize JVGAN with JointVAE base and discriminator.
        
        Args:
            *args: Positional arguments passed to JointVAE
            **kwargs: Keyword arguments passed to JointVAE
                     in_channels: Number of input channels (also used for discriminator)
        """
        super(JVGAN, self).__init__(*args, **kwargs)
        # Discriminator for adversarial training
        # Assuming input is 1 channel as per usage in FINAL_JVGAN.py
        # Discriminator takes 64x64 images
        self.discriminator = Discriminator(in_channels=kwargs.get('in_channels', 1))

    def discriminate(self, x):
        """
        Get discriminator probability for input images.
        
        High probability indicates the discriminator thinks the image is "real"
        (i.e., from the training distribution, not reconstructed).
        
        Args:
            x (Tensor): Input image [B x C x H x W]
        
        Returns:
            Tensor: Real/fake probability [B]
        """
        return self.discriminator(x)