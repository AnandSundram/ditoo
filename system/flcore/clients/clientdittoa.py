# system/flcore/clients/clientdittoa.py
import numpy as np
import torch
import copy
from .clientditto import ClientDitto # Assuming clientditto.py is in the same folder

class ClientDittoA(ClientDitto):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        # New attributes for adaptive logic
        self.alpha = args.alpha # Sensitivity gain (add to args)
        self.tau = args.tau     # Clipping threshold (add to args)

        # To store received info from server
        self.received_extra_info = {}
        # To store info to send back to server
        self.return_extra_info = {}

    def set_extra_info(self, info: dict):
        """Receives extra info (like Lg) from the server."""
        self.received_extra_info = info

    def clear_extra_info(self):
        """Clears stored info after a round."""
        self.received_extra_info = {}
        self.return_extra_info = {}

    @property
    def extra_info(self):
        """Allows server to retrieve info after training."""
        return self.return_extra_info

    def calculate_loss_on_global(self):
        """Calculates Li(wt): this client's loss on the current global model."""
        self.model.eval() # Use self.model which holds the global parameters
        total_loss = 0
        count = 0
        with torch.no_grad():
            for i, (x, y) in enumerate(self.train_loader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                output = self.model(x)
                loss = self.loss(output, y)

                total_loss += loss.item() * y.size(0)
                count += y.size(0)

        return total_loss / count if count > 0 else 0

    def train(self):
        # Get the training dataloader
        trainloader = self.load_train_data()
        # self.model contains the global model parameters received from the server

        # Keep a copy of the original global model for the prox term anchor
        anchor_model = copy.deepcopy(self.model)
        anchor_model.eval()

        # == ADAPTIVE LAMBDA CALCULATION ==
        global_reference_loss = self.received_extra_info.get("global_reference_loss", 0.0)

        # Calculate Li(wt) using the current global model (self.model)
        local_loss_on_global = self.calculate_loss_on_global()

        # Calculate Δi(t)
        delta_i = local_loss_on_global - global_reference_loss

        # Calculate λi(t)
        lambda_i = self.alpha * np.clip(delta_i, 0, self.tau)

        print(f"    Client {self.id}: Li(wt)={local_loss_on_global:.4f}, Δi={delta_i:.4f}, Adaptive λi={lambda_i:.4f}")

        # Store Li(wt) to send back to server
        self.return_extra_info['local_loss_on_global'] = local_loss_on_global
        # == END ADAPTIVE LAMBDA CALCULATION ==


        # == DITTO TRAINING LOGIC (Copied & Modified from ClientDitto.train) ==

        # --- 1. Train Global Model ('w' update) ---
        self.model.train()
        # Use standard optimizer from ClientDitto
        optimizer_w = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate)
        for epoch in range(self.local_epochs):
            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                optimizer_w.zero_grad()
                output = self.model(x)
                loss_w = self.loss(output, y)
                loss_w.backward()
                optimizer_w.step()

        # Store the updated global model parameters (these will be sent back)
        self.update_parameters = {k: v.cpu() for k, v in self.model.state_dict().items()}


        # --- 2. Train Personalized Model ('v' update) ---
        # self.local_model holds the personalized parameters (v_k)
        self.local_model.train()
        optimizer_v = torch.optim.SGD(self.local_model.parameters(), lr=self.learning_rate)

        for epoch in range(self.local_epochs): # Or maybe a different number of epochs?
            for i, (x, y) in enumerate(trainloader):
                if type(x) == type([]):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                optimizer_v.zero_grad()
                output_v = self.local_model(x)
                loss_v_local = self.loss(output_v, y) # Li(v)

                # Proximal Term Calculation
                prox_loss = 0.0
                for v_param, w_param in zip(self.local_model.parameters(), anchor_model.parameters()):
                    prox_loss += torch.sum((v_param - w_param.detach())**2)

                # **MODIFIED**: Use adaptive lambda_i
                total_loss_v = loss_v_local + (lambda_i / 2.0) * prox_loss

                total_loss_v.backward()
                optimizer_v.step()

        # We DO NOT send self.local_model back, it stays on the client.
        # Only the updated global model (self.update_parameters) is sent.
