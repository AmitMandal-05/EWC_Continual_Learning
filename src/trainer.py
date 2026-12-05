import torch
import torch.nn as nn
from copy import deepcopy

print("--- INITIALIZING EWC TRAINER ENGINE ---")

class EWCTrainer:
    def __init__(self, model, dataloaders, device, lambda_ewc=1000):
        """
        Blueprint Page 4: EWC Mechanism Setup
        lambda_ewc = 1000 (Importance weight strength)
        """
        self.model = model.to(device)
        self.dataloaders = dataloaders # Dictionary of dataloaders for tasks
        self.device = device
        self.lambda_ewc = lambda_ewc
        
        # Memory storage for previous tasks
        self.fisher_matrices = {} # Will store F1, F2, F3...
        self.optimal_weights = {} # Will store theta_1, theta_2...
        
        self.criterion = nn.MSELoss()

    def compute_fisher_matrix(self, task_id, dataloader):
        """
        Blueprint Page 4: Fisher Information Matrix Calculation
        F_i = E[(dL/d_theta)^2]
        """
        print(f"Calculating Fisher Information Matrix for Task {task_id}...")
        self.model.eval()
        fisher_matrix = {}
        
        # Initialize Fisher matrix with zeros
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                fisher_matrix[name] = torch.zeros_like(param.data)

        # Accumulate gradients (dL/d_theta)^2
        num_samples = 0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            self.model.zero_grad()
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    # Square the gradients and add
                    fisher_matrix[name] += param.grad.data ** 2
            
            num_samples += 1
            
        # Average over all samples
        for name in fisher_matrix:
            fisher_matrix[name] /= num_samples
            
        return fisher_matrix

    def ewc_loss(self, task_id):
        """
        Blueprint Page 1 & 5: Accumulating EWC Penalty Loss
        Loss = MSE + (lambda/2) * sum(F_i * (theta - theta_i)^2)
        """
        penalty = 0.0
        # Iterate over all previous tasks
        for prev_task in range(1, task_id):
            if prev_task in self.fisher_matrices:
                fisher = self.fisher_matrices[prev_task]
                opt_weights = self.optimal_weights[prev_task]
                
                for name, param in self.model.named_parameters():
                    if param.requires_grad and name in fisher:
                        # (lambda / 2) * F_i * (current_weight - old_optimal_weight)^2
                        penalty += (self.lambda_ewc / 2) * torch.sum(fisher[name] * (param - opt_weights[name]) ** 2)
        return penalty

    def train_task(self, task_id, epochs=45, lr=0.001):
        """
        Trains a specific task (1 to 4) using standard MSE + EWC Penalty
        """
        print(f"\n========== STARTING TRAINING FOR TASK {task_id} ==========")
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        train_loader = self.dataloaders[f'task{task_id}_train']
        
        self.model.train()
        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            
            # Simple Learning Rate Decay (As per Blueprint Page 5)
            if epoch == 16:
                for g in optimizer.param_groups: g['lr'] = lr * 0.5
            if epoch == 31:
                for g in optimizer.param_groups: g['lr'] = lr * 0.2
            
            for inputs, targets in train_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)
                optimizer.zero_grad()
                
                # 1. Forward pass
                outputs = self.model(inputs)
                
                # 2. Calculate Base Loss (MSE)
                mse_loss = self.criterion(outputs, targets)
                
                # 3. Add EWC Penalty (will be 0 for Task 1)
                penalty_loss = self.ewc_loss(task_id)
                loss = mse_loss + penalty_loss
                
                # 4. Backward & Optimize
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            if epoch % 15 == 0 or epoch == 1:
                print(f"Epoch {epoch}/{epochs} | Total Loss: {total_loss/len(train_loader):.4f} | EWC Penalty: {penalty_loss:.4f}" if isinstance(penalty_loss, float) else f"Epoch {epoch}/{epochs} | Total Loss: {total_loss/len(train_loader):.4f} | EWC Penalty: {penalty_loss.item():.4f}")
                
        # --- Post-Training Operations ---
        print(f"Task {task_id} Training Complete! Saving optimal weights and calculating Fisher Matrix...")
        
        # Save the optimal weights (theta_i*)
        self.optimal_weights[task_id] = {n: p.clone().detach() for n, p in self.model.named_parameters() if p.requires_grad}
        
        # Calculate and save Fisher Matrix for this task (F_i)
        self.fisher_matrices[task_id] = self.compute_fisher_matrix(task_id, train_loader)
        
        return self.model

if __name__ == "__main__":
    print("✅ trainer.py is successfully loaded with EWCTrainer!")