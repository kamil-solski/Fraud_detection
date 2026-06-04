"""Reusable argparse utilities for consistent CLI across the project."""

import argparse


def str_to_bool(value):
    """
    Convert string to boolean for argparse.
    
    Accepts: true/false, yes/no, y/n, 1/0 (case-insensitive)
    
    Args:
        value: String or boolean value
        
    Returns:
        bool: Converted boolean value
        
    Raises:
        argparse.ArgumentTypeError: If value cannot be converted
        
    Examples:
        --fit true
        --fit false
        --offline yes
        --offline no
    """
    if isinstance(value, bool):
        return value
    
    if value.lower() in ('true', 't', 'yes', 'y', '1'):
        return True
    elif value.lower() in ('false', 'f', 'no', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError(
            f"Boolean value expected. Got '{value}'. "
            f"Use: true/false, yes/no, y/n, or 1/0"
        )

