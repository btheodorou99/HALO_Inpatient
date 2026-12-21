'''
    code by Brandon Theodorou
    Original GPT-2 Paper and repository here: https://github.com/openai/gpt-2
    Original GPT-2 Pytorch Model: https://github.com/huggingface/pytorch-pretrained-BERT
    GPT-2 Pytorch Model Derived From: https://github.com/graykode/gpt-2-Pytorch
'''
class HALOConfig(object):
    def __init__(
            self,
            # ---- CERT r4.2 Settings (Test Settings For Computer) ----
            # total_vocab_size=63,
            # code_vocab_size=50,
            # label_vocab_size=10,
            # special_vocab_size=3,
            # n_positions=39,
            # n_ctx=31,
            # n_embd=128,
            # n_layer=2,
            # n_head=4,
            # layer_norm_epsilon=1e-5,
            # initializer_range=0.02,
            # batch_size=16,
            # sample_batch_size=256,
            # epoch=2,
            # pos_loss_weight=None,
            # lr=1e-4,

            # ---- CERT r4.2 Settings (Cluster Preset: 50 Epochs) ----
            code_vocab_size=50, # Number of activity tags
            label_vocab_size=10, # 3 insider scenarios + 7 functional units
            special_vocab_size=3, # [Start], [End], [Pad]
            total_vocab_size=63, # Total 
            n_positions=39, # Pos embedding size
            n_ctx=31, # Max sequence length: START + label + 28 days + 1 spare
            
            # The following parameters remain the same as in the original HALO configurations
            n_embd=768,
            n_layer=12,
            n_head=12,
            layer_norm_epsilon=1e-5,
            initializer_range=0.02,
            batch_size=48,
            sample_batch_size=256,
            epoch=50,
            pos_loss_weight=None,
            lr=1e-4,

            # ---- ORIGINAL HALO Settings (MIMIC-III Health Data) ----
            # total_vocab_size=6869,
            # code_vocab_size=6841,
            # label_vocab_size=25,
            # special_vocab_size=3,
            # n_positions=56,
            # n_ctx=48,
            # n_embd=768,
            # n_layer=12,
            # n_head=12,
            # layer_norm_epsilon=1e-5,
            # initializer_range=0.02,
            # batch_size=48,
            # sample_batch_size=256,
            # epoch=50,
            # pos_loss_weight=None,
            # lr=1e-4,
    ):
        self.total_vocab_size = total_vocab_size
        self.code_vocab_size = code_vocab_size
        self.label_vocab_size = label_vocab_size
        self.special_vocab_size = special_vocab_size
        self.n_positions = n_positions
        self.n_ctx = n_ctx
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.batch_size = batch_size
        self.sample_batch_size = sample_batch_size
        self.epoch = epoch
        self.pos_loss_weight = pos_loss_weight
        self.lr = lr
