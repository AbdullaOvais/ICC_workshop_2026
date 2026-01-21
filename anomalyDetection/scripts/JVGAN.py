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
    num_iter = 1

    def __init__(self,
                 in_channels: int,
                 latent_dim: int,
                 categorical_dim: int,
                 height: int,
                 width: int,
                 latent_min_capacity: float =0.,
                 latent_max_capacity: float = 25.,
                 latent_gamma: float = 30.,
                 latent_num_iter: int = 25000,
                 categorical_min_capacity: float =0.,
                 categorical_max_capacity: float = 25.,
                 categorical_gamma: float = 30.,
                 categorical_num_iter: int = 25000,
                 hidden_dims: List = None,
                 temperature: float = 0.5,
                 anneal_rate: float = 3e-5,
                 anneal_interval: int = 100, # every 100 batches
                 alpha: float = 30.,
                 **kwargs) -> None:
        super(JointVAE, self).__init__()

        self.height = height
        self.width = width
        self.latent_dim = latent_dim
        self.categorical_dim = categorical_dim
        self.temp = temperature
        self.min_temp = temperature
        self.anneal_rate = anneal_rate
        self.anneal_interval = anneal_interval
        self.alpha = alpha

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
            hidden_dims = [32, 64, 128, 256, 512]

        # Build Encoder
        for h_dim in hidden_dims:
            modules.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels=h_dim,
                              kernel_size= 3, stride= 2, padding  = 1),
                    nn.BatchNorm2d(h_dim),
                    nn.LeakyReLU())
            )
            in_channels = h_dim

        self.encoder = nn.Sequential(*modules)
        # Calculate flattened size
        with torch.no_grad():
            dummy_input = torch.randn(1, self.original_in_channels, self.height, self.width)
            dummy_output = self.encoder(dummy_input)
            self.flattened_size = dummy_output.view(1, -1).size(1)
            self.encoder_output_shape = dummy_output.shape[1:]  # (C, H, W)
        self.fc_mu = nn.Linear(self.flattened_size, self.latent_dim)
        self.fc_var = nn.Linear(self.flattened_size, self.latent_dim)
        self.fc_z = nn.Linear(self.flattened_size, self.categorical_dim)

        # Build Decoder
        modules = []

        self.decoder_input = nn.Linear(self.latent_dim + self.categorical_dim,
                                       self.flattened_size)

        hidden_dims.reverse()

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

        self.final_layer = nn.Sequential(
                            nn.ConvTranspose2d(hidden_dims[-1],
                                               hidden_dims[-1],
                                               kernel_size=3,
                                               stride=2,
                                               padding=1,
                                               output_padding=1),
                            nn.BatchNorm2d(hidden_dims[-1]),
                            nn.LeakyReLU(),
                            nn.Conv2d(hidden_dims[-1], out_channels= self.original_in_channels,
                                      kernel_size= 3, padding= 1),
                            nn.Tanh())
        self.sampling_dist = torch.distributions.OneHotCategorical(1. / categorical_dim * torch.ones((self.categorical_dim, 1)))

    def encode(self, input: Tensor) -> List[Tensor]:
        """
        Encodes the input by passing through the encoder network
        and returns the latent codes.
        :param input: (Tensor) Input tensor to encoder [B x C x H x W]
        :return: (Tensor) Latent code [B x D x Q]
        """
        result = self.encoder(input)
        result = torch.flatten(result, start_dim=1)

        # Split the result into mu and var components
        # of the latent Gaussian distribution
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        z = self.fc_z(result)
        z = z.view(-1, self.categorical_dim)
        return [mu, log_var, z]

    def decode(self, z: Tensor) -> Tensor:
        """
        Maps the given latent codes
        onto the image space.
        :param z: (Tensor) [B x D x Q]
        :return: (Tensor) [B x C x H x W]
        """
        result = self.decoder_input(z)
        result = result.view(-1, *self.encoder_output_shape)
        result = self.decoder(result)
        result = self.final_layer(result)
        # Interpolate to match input size
        result = F.interpolate(result, size=(self.height, self.width), mode='bilinear', align_corners=False)
        return result

    def reparameterize(self,
                       mu: Tensor,
                       log_var: Tensor,
                       q: Tensor,
                       eps:float = 1e-7) -> Tensor:
        """
        Gumbel-softmax trick to sample from Categorical Distribution
        :param mu: (Tensor) mean of the latent Gaussian  [B x D]
        :param log_var: (Tensor) Log variance of the latent Gaussian [B x D]
        :param q: (Tensor) Categorical latent Codes [B x Q]
        :return: (Tensor) [B x (D + Q)]
        """

        std = torch.exp(0.5 * log_var)
        e = torch.randn_like(std)
        z = e * std + mu

        # Sample from Gumbel
        u = torch.rand_like(q)
        g = - torch.log(- torch.log(u + eps) + eps)

        # Gumbel-Softmax sample
        s = F.softmax((q + g) / self.temp, dim=-1)
        s = s.view(-1, self.categorical_dim)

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
        :param mu: (Tensor) Mean of the latent Gaussian [B x D]
        :param log_var: (Tensor) Log variance of the latent Gaussian [B x D]
        :param q: (Tensor) Categorical latent codes [B x Q]
        :param n: (int) Number of Monte Carlo samples
        :param eps: (float) Small constant for numerical stability
        :return: (Tensor) [n x B x (D + Q)] - n samples for each input in the batch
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
        
        # Stack to [n x B x (D + Q)]
        return torch.stack(samples, dim=0)

    def forward(self, input: Tensor, **kwargs) -> List[Tensor]:
        mu, log_var, q = self.encode(input)
        z = self.reparameterize(mu, log_var, q)
        return  [self.decode(z), input, q, mu, log_var]

    def loss_function(self,
                      *args,
                      **kwargs) -> dict:
        """
        Computes the VAE loss function.
        KL(N(\mu, \sigma), N(0, 1)) = \log \frac{1}{\sigma} + \frac{\sigma^2 + \mu^2}{2} - \frac{1}{2}
        :param args:
        :param kwargs:
        :return:
        """
        recons = args[0]
        input = args[1]
        q = args[2]
        mu = args[3]
        log_var = args[4]

        q_p = F.softmax(q, dim=-1) # Convert the categorical codes into probabilities


        kld_weight = kwargs['M_N'] # Account for the minibatch samples from the dataset
        batch_idx = kwargs['batch_idx']

        # Anneal the temperature at regular intervals
        if batch_idx % self.anneal_interval == 0 and self.training:
            self.temp = np.maximum(self.temp * np.exp(- self.anneal_rate * batch_idx),
                                   self.min_temp)

        recons_loss =F.mse_loss(recons, input, reduction='mean')

        # Adaptively increase the discrinimator capacity
        disc_curr = (self.disc_max - self.disc_min) * \
                    self.num_iter/ float(self.disc_iter) + self.disc_min
        disc_curr = min(disc_curr, np.log(self.categorical_dim))

        # KL divergence between gumbel-softmax distribution
        eps = 1e-7

        # Entropy of the logits
        h1 = q_p * torch.log(q_p + eps)
        # Cross entropy with the categorical distribution
        h2 = q_p * np.log(1. / self.categorical_dim + eps)
        kld_disc_loss = torch.mean(torch.sum(h1 - h2, dim =1), dim=0)

        # Compute Continuous loss
        # Adaptively increase the continuous capacity
        cont_curr = (self.cont_max - self.cont_min) * \
                    self.num_iter/ float(self.cont_iter) + self.cont_min
        cont_curr = min(cont_curr, self.cont_max)

        kld_cont_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu ** 2 - log_var.exp(),
                                                    dim=1),
                                   dim=0)
        capacity_loss = self.disc_gamma * torch.abs(disc_curr - kld_disc_loss) + \
                        self.cont_gamma * torch.abs(cont_curr - kld_cont_loss)
        # kld_weight = 1.2
        loss = self.alpha * recons_loss + kld_weight * capacity_loss

        if self.training:
            self.num_iter += 1
        return {'loss': loss, 'Reconstruction_Loss':recons_loss, 'Capacity_Loss':capacity_loss}

    def sample(self,
               num_samples:int,
               current_device: int, **kwargs) -> Tensor:
        """
        Samples from the latent space and return the corresponding
        image space map.
        :param num_samples: (Int) Number of samples
        :param current_device: (Int) Device to run the model
        :return: (Tensor)
        """
        # [S x D]
        z = torch.randn(num_samples,
                        self.latent_dim)

        M = num_samples
        np_y = np.zeros((M, self.categorical_dim), dtype=np.float32)
        np_y[range(M), np.random.choice(self.categorical_dim, M)] = 1
        np_y = np.reshape(np_y, [M , self.categorical_dim])
        q = torch.from_numpy(np_y)

        # z = self.sampling_dist.sample((num_samples * self.latent_dim, ))
        z = torch.cat([z, q], dim = 1).to(current_device)
        samples = self.decode(z)
        return samples

    def generate(self, x: Tensor, **kwargs) -> Tensor:
        """
        Given an input image x, returns the reconstructed image
        :param x: (Tensor) [B x C x H x W]
        :return: (Tensor) [B x C x H x W]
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
        :param train_loader: DataLoader for training data
        :param val_loader: Optional DataLoader for validation data
        :param epochs: Number of training epochs
        :param lr: Learning rate
        :param device: Device to train on ('cuda' or 'cpu'). Auto-detected if None.
        :param save_path: Path to save the best model. If None, model is not saved.
        :param save_best: If True, save the model with best validation loss
        :param verbose: If True, print training progress
        :return: Dictionary containing training history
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
        :param data_loader: DataLoader for evaluation data
        :param device: Device to evaluate on
        :return: Tuple of (total_loss, reconstruction_loss, capacity_loss)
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
        Run inference on input data.
        :param data: Input tensor [B x C x H x W]
        :param model_path: Optional path to load model weights. If None, uses current weights.
        :param device: Device to run inference on
        :param n_mc_samples: Number of Monte Carlo samples for uncertainty estimation.
                            If 1, returns single reconstruction. If >1, returns mean and std.
        :return: Dictionary containing:
                 - 'reconstruction': Reconstructed output [B x C x H x W]
                 - 'mu': Latent mean [B x D]
                 - 'log_var': Latent log variance [B x D]
                 - 'q': Categorical logits [B x Q]
                 - 'z': Combined latent code [B x (D + Q)]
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
        :param data: Input tensor [B x C x H x W]
        :param model_path: Optional path to load model weights
        :param device: Device to run on
        :param n_mc_samples: Number of MC samples for uncertainty estimation
        :return: Dictionary containing:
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
        :param path: Path to save the model
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save({
            'model_state_dict': self.state_dict(),
            'num_iter': self.num_iter,
            'temp': self.temp
        }, path)

    def load_model(self, path: str, device: Optional[str] = None) -> None:
        """
        Load model weights from disk and store in class.
        :param path: Path to the saved model
        :param device: Device to load the model to
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint['model_state_dict'])
        self.num_iter = checkpoint.get('num_iter', 1)
        self.temp = checkpoint.get('temp', self.min_temp)
        self.to(device)

class Discriminator(nn.Module):
    def __init__(self, in_channels=1):
        super(Discriminator, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1),  # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(32, 64, 4, 2, 1),  # 16x16
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, 4, 2, 1),  # 8x8
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, 4, 2, 1),  # 4x4
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)

class JVGAN(JointVAE):
    """
    JVGAN: Joint VAE-GAN for Anomaly Detection
    Combines JointVAE with a Discriminator for adversarial training.
    """
    def __init__(self, *args, **kwargs):
        super(JVGAN, self).__init__(*args, **kwargs)
        # Assuming input is 1 channel as per usage in FINAL_JVGAN.py
        # Discriminator takes 64x64 images
        self.discriminator = Discriminator(in_channels=kwargs.get('in_channels', 1))

    def discriminate(self, x):
        return self.discriminator(x)
        self.to(device)