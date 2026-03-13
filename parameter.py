"""
Code for parameters of VMs in hybrid cloud and the training process.
"""
from collections import namedtuple
Args = namedtuple('Args',[
    'task_num', 'VM_num', 'private_cloud_num', 'public_cloud_num', 'vm_cost', 'vm_speed', 'vm_type', 
    'privacy_factor', 'vm_security_authentication', 'vm_security_confidentiality', 'vm_security_integrity'
])

args = Args(
    task_num = 30,
    VM_num = 12,
    private_cloud_num = 6,
    public_cloud_num = 6,



    # VM=12
    vm_cost = [1, 1, 1.1, 1.1, 1.2, 1.2, 1.3, 1.3, 1.4, 1.4, 1.5, 1.5],
    vm_speed = [1, 1, 1.5, 1.5, 2, 2, 2.5, 2.5, 3, 3, 3.5, 3.5],
    vm_type = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    privacy_factor = 0.5,
    vm_security_authentication = [1, 0.734, 1, 0.786, 1, 0.912, 1, 0.756, 1, 0.623, 1, 0.874],
    vm_security_confidentiality = [1, 0.891, 1, 0.823, 1, 0.701, 1, 0.764, 1, 0.832, 1, 0.693],
    vm_security_integrity = [1, 0.782, 1, 0.756, 1, 0.854, 1, 0.934, 1, 0.876, 1, 0.767],
)