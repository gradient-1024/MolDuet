"""Sample No-pooling from its final EMA and portable pocket-pair requests."""
from molduet.batch_generate import main
from . import CHECKPOINT_PURPOSE

if __name__ == '__main__':
    main(package='molduet_abl', purpose=CHECKPOINT_PURPOSE)
