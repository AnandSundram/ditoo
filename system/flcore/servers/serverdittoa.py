import numpy as np
import time
import torch
import copy # Moved import copy to the top

# Assuming serverditto.py and serverbase.py are in the same directory
# Use a more explicit relative import if needed, but '.' should work if in the same package
from flcore.servers.serverditto import Ditto  # Use absolute import instead of relative

class ServerDittoA(Ditto):
    """
    Server for the Ditto-Adaptive (DittoA) algorithm.
    Inherits from ServerDitto and adds logic to manage and distribute
    the smoothed global reference loss (Lg) and process client losses (Li).
    """
    def __init__(self, args, times, **kwargs):
        # Initialize ServerDitto first (match other servers' constructor signature)
        super().__init__(args, times, **kwargs)

        # Read DittoA-specific parameters with backward-compatible fallbacks
        # Preferred names: dittoa_alpha, dittoa_tau. Fall back to alpha/tau if those aren't provided.
        self.alpha = getattr(args, 'dittoa_alpha', None)
        if self.alpha is None:
            # fallback to generic --alpha if present
            self.alpha = getattr(args, 'alpha', 0.1)

        self.tau = getattr(args, 'dittoa_tau', None)
        if self.tau is None:
            self.tau = getattr(args, 'tau', 0.5)

        # beta: prefer --dittoa_beta to avoid conflicts; fall back to generic --beta
        self.beta = getattr(args, 'dittoa_beta', None)
        if self.beta is None:
            self.beta = getattr(args, 'beta', 0.9)

        # New attributes for adaptive logic
        self.global_reference_loss = 0.0  # Lg(wt) - Initialized to 0
        self.current_round_for_ema = 0 # Counter for EMA calculation
        # Initialize client_W properly here if needed by the base class logic you inherit
        self.client_W = {} # Corrected variable name

        print(f"Initialized ServerDittoA with alpha={self.alpha}, tau={self.tau}, beta={self.beta}")

    def send_models(self):
        """Modified send_models to include the global_reference_loss."""
        # ... (no changes in this method from the previous version) ...
        # ... (rest of send_models method) ...
        assert (len(self.selected_clients) > 0)

        start_time = time.time()
        for client in self.selected_clients:
            # Send the global model state dictionary using the standard client API
            # (clients expose set_parameters in Client base)
            client.set_parameters(self.global_model)

            # **NEW**: Send the global reference loss. current_round is omitted
            # because Server doesn't maintain a per-round counter attribute by default.
            extra_info = {
                "global_reference_loss": self.global_reference_loss,
                "current_round": None
            }
            # Prefer a client-provided setter, otherwise attach the info directly
            if hasattr(client, 'set_extra_info') and callable(getattr(client, 'set_extra_info')):
                client.set_extra_info(extra_info)
            else:
                # Attach for later reading by server (aggregate_parameters checks client.extra_info)
                try:
                    client.extra_info = extra_info
                except Exception:
                    print(f"Warning: Could not attach extra_info to client {getattr(client, 'id', '<unknown>')}")

        end_time = time.time()
        print(f"Time cost for sending models and Lg: {end_time - start_time:.4f}s")


    def aggregate_parameters(self):
        """Aggregate parameters using uploaded_models/uploaded_weights and update Lg(wt)."""
        assert (len(self.selected_clients) > 0)

        start_time = time.time()

        # Standard aggregation using uploaded_models (same as Server.aggregate_parameters)
        if not hasattr(self, 'uploaded_models') or len(self.uploaded_models) == 0:
            print("Warning: No uploaded models to aggregate.")
            return

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

        aggregate_time = time.time()
        print(f"Time cost for standard aggregation: {aggregate_time - start_time:.4f}s")

        # Calculate Lg(wt) using losses returned by clients
        client_losses_li = []
        for client in self.selected_clients:
            if hasattr(client, 'extra_info') and client.extra_info and 'local_loss_on_global' in client.extra_info:
                client_losses_li.append(client.extra_info['local_loss_on_global'])
            else:
                print(f"Warning: Client {getattr(client, 'id', '<unknown>')} did not return local_loss_on_global in extra_info.")

        # Update Lg(wt) using EMA
        self._update_global_loss(client_losses_li)

        # Optional: Clear client extra info if it persists across rounds
        for client in self.selected_clients:
            if hasattr(client, 'clear_extra_info'):
                client.clear_extra_info()

        end_time = time.time()
        print(f"Time cost for Lg calculation: {end_time - aggregate_time:.4f}s")


    def _update_global_loss(self, client_losses):
        """Internal: Updates the smoothed global reference loss L𝑔(W𝑡) using EMA."""
        # ... (no changes in this method from the previous version) ...
        # ... (rest of _update_global_loss method) ...
        if not client_losses:
            print("Warning: No client losses received. Global reference loss Lg not updated.")
            return

        # Simple average of reported Li(wt) values
        round_avg_client_loss = np.mean(client_losses)

        if self.current_round_for_ema == 0:
            # Initialize Lg on the first round clients report losses
            self.global_reference_loss = round_avg_client_loss
        else:
            # Apply EMA smoothing
            self.global_reference_loss = (self.beta * self.global_reference_loss) + \
                                         ((1 - self.beta) * round_avg_client_loss)

        print(f"  Server: Avg client loss Li(wt) this round: {round_avg_client_loss:.4f}")
        print(f"  Server: Updated global reference loss Lg(wt): {self.global_reference_loss:.4f}")

        self.current_round_for_ema += 1 # Increment EMA counter
