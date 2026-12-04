# **************************************************************************
# *
# * Authors:     J.M. De la Rosa Trevin (delarosatrevin@scilifelab.se) [1]
# *              Peter Horvath (phorvath@cnb.csic.es) [2]
# *
# * [1] SciLifeLab, Stockholm University
# * [2] I2PC
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************

import os

import pwem
import pyworkflow.utils as pwutils
import pyworkflow as pw

from .constants import *


__version__ = '3.2.0'
_references = ['Bepler2018']
_logo = "topaz_logo.jpeg"


def pytorchCudaFor(cudaVersion):
    """The pytorch-cuda that PyTorch 2.3.1 is built for, for a machine's CUDA: 11.8 for CUDA 11, 12.1 for CUDA 12
    or newer. Asking for the machine's own version (e.g. 12.4, only built from PyTorch 2.4) left conda the CPU build
    as the only one, and the installation failed. pytorch-cuda brings its own CUDA runtime: the GPU driver is what
    must be new enough."""
    try:
        major = int(str(cudaVersion).split(".")[0])
    except (TypeError, ValueError):
        return "11.8"
    return "11.8" if major < 12 else "12.1"


class Plugin(pwem.Plugin):
    _supportedVersions = VERSIONS
    _url = "https://github.com/scipion-em/scipion-em-topaz"

    @classmethod
    def _defineVariables(cls):
        cls._defineVar(TOPAZ_ENV_ACTIVATION, DEFAULT_ACTIVATION_CMD)

    @classmethod
    def getTopazEnvActivation(cls):
        """ Remove the scipion home and activate the conda topaz environment. """
        activation = cls.getVar(TOPAZ_ENV_ACTIVATION)
        scipionHome = pw.Config.SCIPION_HOME + os.path.sep

        return activation.replace(scipionHome, "", 1)

    @classmethod
    def getEnviron(cls):
        """ Setup the environment variables needed to launch topaz. """
        environ = pwutils.Environ(os.environ)
        if 'PYTHONPATH' in environ:
            # this is required for python virtual env to work
            del environ['PYTHONPATH']
        return environ

    @classmethod
    def getDependencies(cls):
        # try to get CONDA activation command
        condaActivationCmd = cls.getCondaActivationCmd()
        neededProgs = ['wget']
        if not condaActivationCmd:
            neededProgs.append('conda')

        return neededProgs

    @classmethod
    def defineBinaries(cls, env):

        cls.addTopazPackage(env, TOPAZ_DEFAULT_VER_NUM,
                            default=True)

    @classmethod
    def addTopazPackage(cls, env, version, default=False):
        TOPAZ_INSTALLED = 'topaz_%s_installed' % version
        ENV_NAME = getTopazEnvName(version)
        # try to get CONDA activation command
        installationCmd = cls.getCondaActivationCmd()

        # Create the environment
        installationCmd += 'conda create -y -n %s python=3.10 &&'\
                           % ENV_NAME

        # Activate the new environment
        installationCmd += 'conda activate %s &&' % ENV_NAME

        cudaVersion = pytorchCudaFor(cls.getVersionFromPath(pwem.Config.CUDA_LIB, pattern="cuda",
                                                            default="11.6"))

        # Install a compatible CUDA-enabled PyTorch stack. Restrict channels
        # so user-level Conda configuration cannot replace it with a CPU build.
        installationCmd += (
            'conda install -y --override-channels --strict-channel-priority '
            'topaz=%s fsspec pytorch==2.3.1 torchvision==0.18.1 '
            "pytorch-cuda=%s 'mkl<2024.1' 'setuptools<81' "
            '-c pytorch -c nvidia -c tbepler -c defaults &&'
            % (version, cudaVersion)
        )

        # Do not mark the package as installed until the runtime is usable.
        installationCmd += (
            'python -c "import torch, torchvision; '
            'assert torch.version.cuda is not None" &&'
        )
        installationCmd += 'topaz --help >/dev/null &&'

        # Flag installation finished
        installationCmd += 'touch %s' % TOPAZ_INSTALLED

        topaz_commands = [(installationCmd, TOPAZ_INSTALLED)]

        envPath = os.environ.get('PATH', "")
        # keep path since conda likely in there
        installEnvVars = {'PATH': envPath} if envPath else None
        env.addPackage('topaz', version=version,
                       tar='void.tgz',
                       commands=topaz_commands,
                       neededProgs=cls.getDependencies(),
                       default=default,
                       vars=installEnvVars)

    @classmethod
    def runTopaz(cls, protocol, program, args, cwd=None):
        """ Run Topaz command from a given protocol. """
        fullProgram = '%s %s && %s' % (cls.getCondaActivationCmd(),
                                       cls.getTopazEnvActivation(), program)
        protocol.runJob(fullProgram, args, env=cls.getEnviron(), cwd=cwd)
