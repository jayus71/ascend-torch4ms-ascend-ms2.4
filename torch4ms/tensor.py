import threading
import logging
import sys
import contextlib
from typing import Optional, Any
import torch._dispatch
# no_dispatch闂備線娼婚懙褰掑汲閻掝摳ch._dispatch婵犵妾ч崑鎾绘惞椤愵澀娣┑?
import mindspore
import mindspore.numpy as mnp
import numpy as np
import itertools
import torch
import torch.utils._pytree as torch_pytree
import torch.utils._mode_utils as mode_utils
import torch.utils._python_dispatch as torch_dispatch
from mindspore import Tensor as ms_Tensor
from mindspore import Parameter
from mindspore import nn
from mindspore import ops
from torch4ms.view import View
from torch4ms import config
from torch4ms.ops import mappings, ops_registry
from torch4ms import amp

logger = logging.getLogger(__name__)


class OperatorNotFound(Exception):
    """
    闁荤喐绮庢晶妤呭箰缂佹鐝舵俊顖濆吹閳绘梻鈧箍鍎遍幊搴ㄦ偂閸岀偞鍊甸柣銏犵仛閸も偓缂備降鍔嶉悡锟犲箚閸愵喖绀嬮柡鍡╁墴閹鈽夊▎蹇擃潓闂佹眹鍊曠€氫即骞冮幎鑺ュ亱闁割偆鍠栭弻鐔兼嚋閻㈢妲堥梺鎼炲€栭崕宥夋煕閺囩媴绱抽梺?

    闂佸搫顦弲婊堟偡閵堝鐓傛繝濠傚暣瀹曟帒顫濋崡鐐靛幀闂備浇顕ф俊铏圭磼閵娿儲宓嶉梺瀹犳濞堝窎ch4ms闂備礁鎼崯鐗堟叏閻㈠灚鍏滈柛顐ｆ礀缁犮儵鏌熼鍡楀暟閸樻帡姊洪崫鍕拱闁告梹甯￠弻灞角庨—绺弌rch闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄥ€甸崑鎾绘偨閸偄娈岀紓浣靛妽閻擄繝骞嗛崘顔肩闁绘凹婀竏Spore闂佽楠稿﹢閬嶅磻閻旇偐宓侀柛銉墮缁秹鏌ら幖浣规锭闂備礁鎲￠崹鍦焊閵娧勵潟?
    闂備礁婀辩划顖炲礉濡ゅ懎桅婵鍩栭崑銊╂煏婵犲繒鐣遍柣鎾存礋閹綊宕堕妷銉ュ闂佺懓銈搁弨閬嶅箯閸涱収鐓ラ柛鎰╁姀椤斿姊洪悡搴ｆ瀮婵☆偄瀚伴幆鍐╃節濮橆剙鐝樺銈呯箰閹冲繘寮冲鍫熺厵闂傗偓閹邦喖濡介梺鎼炲妸閸旀垵螞娓氣偓閸┾偓闁硅尙澧楅幏鍛存寠婢跺鍞堕梺璇叉唉椤鎯岄鍓т笉闁绘棁銆€閸嬫捇宕烽鐐版埛濡ょ姷鍋涘ú顓熶繆?
    """
    pass


@contextlib.contextmanager
def log_nested(env, message):
    """
    闁诲氦顫夐幐鎼佹嚐椤栫偑鈧啫顭ㄩ崼婵堫啌閻庡箍鍎辩€氼喚绮欐繝鍥ㄧ厸闁告劧绠戦崝姘辩磼缂佹ɑ鈷愮紒瀣槹缁绘繃鎷呴搹瑙勫暣闂備礁鎼崐绋棵洪妸鈺婃晣闁归棿鐒﹂崑鐘绘煕閳╁喚娈曢柣?

    闂備浇顕ф俊铏圭磼閵娿儳顓奸梺瑙勫劤閸熻法绮婇鍫熷仺闂傚嫬瀚敃銏℃媴閾忓湱锛濋梺鍐叉惈鐎氼喚绮绘繝姘厽闁靛鍎遍鈺冪磼娴ｅ摜浠涚紒楦挎铻栧ù锝囨缁辨岸妫呴銏″闁靛洨鍋炵粚杈ㄧ節閸パ呯暢濡炪倖鐗撻崐妤冪矆婢舵劖鍋ㄩ柛鐘崇墬閹便劑骞忛锕€绀冩俊鑼焾椤法鎹勯搹鍓愶絾绻涢悡搴㈠殗闁诡垰鍟村畷鐔煎箚濞嗗緷褰掓晲閸℃瑧鐓勫┑鐐存綑濡繈鐛幋锕€顫呴柨婵嗘川閻ｈ櫣绱撴担鍓插剰闂?
    濠电偛顕慨鎾箠鎼达絿绀婂┑顖氱┎bug_print_each_op闂傚倷鐒﹀妯肩矓閸洘鍋柛鈩冾焽閳绘梻绱掗　绫╅梻浣告惈閸熸娊宕洪弽銊︽珷闁绘ê鍟块杈ㄦ叏濡櫣锛嶇紓鍫濐煼閺屾盯骞嬮悩鎻掑濠碘槅鍋€閺呯偟绮诲☉姗嗘富閻忓繑鐗曟禍?

    Args:
        env: Environment闂佽楠稿﹢閬嶅磻濡吋顐介柕澶嗘櫆閺咁剟鎮橀悙鑸殿棄闁伙箑鐖奸弻娑橆潩閻撳簼鍠婇梺鍛娗滈崐妤冩閺冨牜鏁婇悹浣哥－缁犳岸姊?
        message: 闂佽崵鍠愬ú鎴︽倿閿旇姤娅犻柨鏇炲€哥涵鈧梺鍦暩閺嗙娀姊洪崫鍕殧闁稿氦浜幑銏ゅ棘鎼存挻顫嶉梺鍓插亞閸犲秶妲?
    """
    # 濠电偛顕慨鎾箠鎼粹槄鑰块柟濂夊亰瀹曟ê危閸涘﹣绻嗛柍褜鍓欑壕顓犳兜閳ь剚绻涢幋鐐村碍婵犫拃宥囩暤鐎规洩绻濋幃褔宕奸悤鍌滅闂?
    if env.config.debug_print_each_op:
        print((" " * log_nested.level) + message, file=sys.stderr)
    # 濠电姭鎷冮崨顓濈捕婵犳鍠氶崑鐔烘閹捐鐓涢柛鏇ㄥ幘椤旀帞绱撴担鍝勭彙闁告劑鍔庨崝?
    log_nested.level += 1
    yield
    # 闂備胶鎳撻悘鈺傘亜閿曚礁鐨虹紒杈ㄦ崌閸╋繝宕熼鐙€鍟嬬紓鍌欒兌鐎氬繘宕橀妸褍濮?
    log_nested.level -= 1

# 缂傚倸鍊搁崐鐢稿疾閻愬灚宕叉俊顖濆亹濡垳鎲稿澶婃槬闁糕剝绋戠粈鍡樼節闂堟稒锛嶆繛鍏碱殜閺?
log_nested.level = 0

class Tensor(torch.Tensor):
    """
  torch4ms闂備焦鐪归崝宀€鈧凹鍙冮幃褏鈧湱濮烽悿鈧梺鍛婂姂閸斿酣鎮欐繝鍥ㄢ拺闁圭粯甯炵粻鎶芥偠濮橆厽娅栭柣蹇曞仧閺咁偄鈻撻柆宥嗗仭濞达絿顭堥惃鐠眓dSpore闂備焦鐪归崝宀勫吹閻潡sor

  闂佽崵濮村ú銏ゅ磿瀹曞洦鍋栧ù婊冩啞閹峰懐绮电€ｎ偒妫呭┑鐐茬摠缁矂骞栭悽绉恉Spore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柡浣哥Ф娴狅箓宕愰悢椋庡讲闂備礁婀辩划顖炲礉閹烘梹顐介柛顭戝亞椤╂煡鏌涢埄鍐╃闁荤喆鍨介弻娑樜熼悡搴㈢€诲銈庡亝閸旀瑩鐛幒妤€唯闁靛鍎崇粙澶愭⒑缁嬭法绠抽柛妯犲浂鏁婇柟鎵閸庡秹鏌涢弴鐘插箥婵犵數鍋涢ˇ鏉棵洪埡鍐╊潟婵犻潧娲︽刊鎾煕閵娧呯暢闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墛閸ゅ嫰鏌﹀Ο渚▓婵＄虎鍣ｅ铏规崲閹存惊锝夊箣閿曗偓閹瑰爼鏌熷畡鐗堟拱缂佷緡鍣ｉ弻鐔烘嫚閳╁啰绐旈柣鐘冲姉閸忎堪ndSpore闂備礁婀遍悷鎶藉幢閳哄倹鏉搁梻?
  闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤︻喚绱撻崒娆戠К闁告洦鍋婇弻?torch.Tensor 濠电偛顕慨浼村磿閻㈢鐒靛ǎ鍥閹?PyTorch 闂備焦鐪归崝宀€鈧凹鍠氶幃顔肩暦閸︻厸鍋撻敐鍡忔寗闂備礁鎼悮顐﹀磿椤栫偛鐒?
    """

    @staticmethod
    def __new__(cls, elem, env, requires_grad=False):
        """
        闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙濡﹢鏌熼悽鍨Tensor闂佽楠稿﹢閬嶅磻濡吋顐介柕澶嗘櫆閺咁剟鎮橀悙闈涘付闁宠绻橀弻?torch.Tensor._make_wrapper_subclass
        """
        # 缂備焦鍎抽弸娆戠磼?elem 闂?MindSpore Tensor
        if not isinstance(elem, ms_Tensor):
            elem = ms_Tensor(elem)
        
        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉簵娴滃綊鏌曡箛瀣仼缁楁垿姊洪崨濠勭煀闁活剝鍋愰幃顔肩暦閸︻厸鍋撻敐鍌涙珒缂佽妫濋弻?
        shape = elem.shape
        dtype = elem.dtype
        
        # 闂?MindSpore dtype 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳?PyTorch dtype
        torch_dtype = mappings.ms2t_dtype(dtype)
        return torch.Tensor._make_wrapper_subclass(
            cls,
            shape,
            dtype=torch_dtype,
            device='meta',  # 濠电偠鎻紞鈧繛澶嬫礋瀵?meta 闂佽崵濮抽悞锕傚磿閹跺壙鍥极瀹ュ洣娌柤鎭掑劤椤︻厽绻涢幋鐐村碍闁圭⒈鍋婇幃鍧楀礋椤栨稈鎸冮梺鍛婄⊕椤斿秹姊虹涵鍜佸殐闁哥姵鐗犻幃娲Ω閳轰胶锛滈梺闈涱焾閸庢煡鐓?_elem 濠?
            requires_grad=requires_grad,
        )

    def __init__(self, elem, env, requires_grad=False):
        """
        闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛閸ь柟or闂佽楠稿﹢閬嶅磻濡吋顐?

        Args:
            elem: MindSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濇鐐差儔瀵€燁槻閻犱焦褰冮湁闁绘﹩鍠栭崝銉︾箾閺夋垶顥㈡鐐村灴閿濈偟绮堟繝鐪巒dSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喎鈻撻崼鏇熺厵?
            env: Environment闂佽娴烽弫鎼佹煢閺嵮冾伃闁轰礁绉舵禒锕傛寠婢跺本鈻夐梻浣告啞閸戝綊宕戞径濞掑綊宕卞☉妯碱唹闂侀潧绻堥崹鍦不濮橆剦鐔?
            requires_grad: 闂備礁鎼€氱兘宕规导鏉戠畾濞撴埃鍋撴俊顐＄窔閸┾偓闁硅尙澧楅幏鍛嫚閳╁啯绁伴梺纭呭閹活亞绮婚幒妤婃晣闁告縿鍎虫稉?
        """
        super().__init__()
        # IMPORTANT: For torch.Tensor wrapper subclasses, even attribute assignment can be
        # routed through torch internals and hit TorchFunctionMode as "__set__".
        # Guard all internal attribute writes with DisableTorchFunction.
        with torch._C.DisableTorchFunction():
            object.__setattr__(self, "_env", env)
            object.__setattr__(self, "_requires_grad", requires_grad)
            # torch4ms-side accumulated grad (Tensor or None).
            # NOTE: do NOT use name "_grad" here: PyTorch uses it internally for autograd,
            # and writing it can trigger type checks like "assigned grad expected Tensor".
            object.__setattr__(self, "_t4ms_grad", None)

        # 闂?MindSpore 濠电偞鍨堕幖鈺呭矗韫囨洘顫曟繝闈涙处婵挳鎮归幁鎺戝闁?Parameter 闂備礁鎼ˇ顓㈠磿閺屻儲鍋夐柨婵嗘处婵厧霉閻撳海鎽犲ù鐘筹耿閹兘寮村鍗炲濡炪値鍋呴崕鐔兼煥閺冨倸浜鹃柣锝堜含閳ь剟娼ч埢鍫ユ煕?
        if requires_grad:
            if isinstance(elem, Parameter):
                with torch._C.DisableTorchFunction():
                    object.__setattr__(self, "_elem", elem)
            else:
                if not isinstance(elem, ms_Tensor):
                    elem = ms_Tensor(elem)
                with torch._C.DisableTorchFunction():
                    object.__setattr__(self, "_elem", Parameter(elem))
        else:
            if not isinstance(elem, ms_Tensor):
                elem = ms_Tensor(elem)
            with torch._C.DisableTorchFunction():
                object.__setattr__(self, "_elem", elem)

    def __str__(self):
        return f'torch4ms.Tensor({self._elem})'

    __repr__ = __str__

    def __format__(self, format_spec: str) -> str:
        # torch.Tensor defines __format__ for 0-dim tensors and may print bare numbers.
        # For torch4ms debugging, prefer our explicit string form.
        if format_spec:
            return format(str(self), format_spec)
        return str(self)

    def __getattribute__(self, name: str):
        # Ensure `.grad` is always readable in torch4ms even when torch modes are enabled.
        # PyTorch's native `.grad` slot may not be visible/reliable for wrapper subclasses.
        if name == "grad":
            with torch._C.DisableTorchFunction():
                return object.__getattribute__(self, "_t4ms_grad")
        return super().__getattribute__(name)

    @property
    def shape(self):
        return self._elem.shape

    @property
    def ndim(self):
        return self._elem.ndim

    @property
    def is_nested(self):
        # torch 2.1 Transformer 濠电偞娼欓崥瀣┍濞差亶鏁嬪ù鍏兼綑閻鏌″鍛暯闂佽绻掗崑鐔煎磻閻愬搫鐒电€广儱娲ら懓绺痮rch4ms 闁荤喐绮庢晶妤呭箰閸涘﹥娅犻柣妯虹－閳绘梻鈧箍鍎卞Λ娆撳汲濠婂牊鐓?NestedTensor闂?
        return False

    def size(self, dim=None):
        """
        闂佸搫顦弲婊堝蓟閵娿儍娲冀瑜旈幃鈺冩嫚閸欏浠梻浣圭湽閸斿瞼鈧凹鍓熸俊鐢稿炊閳衡偓閻掑﹪鐓崶銉ュ姢缂佲偓婢舵劖鐓曢煫鍥ㄦ礀鐢埖銇?PyTorch 闂?size() 闂備礁鎼崐鐣岀棯椤撶偟鍩ｅ┑?
        """
        if dim is None:
            return torch.Size(self._elem.shape)
        return self._elem.shape[dim]

    def scatter_(self, dim, index, src, *, reduce=None):
        # Route method-call path to torch4ms scatter implementation to keep
        # behavior aligned with dispatch path used by functional calls.
        from torch4ms.ops.mtorch import tensor_scatter_

        return tensor_scatter_(self, dim, index, src, reduce=reduce)

    def flatten(self, start_dim=0, end_dim=-1):
        # 闂佽閰ｅ褏绱炴繝鍕?PyTorch 闂佽崵濮村ù鍌炲储閾忓湱涓嶉柣鏂垮悑閺咁剚鎱ㄥΟ鑲╁帓闂佽绻掗崑鐐裁洪弽顓熺參?[start_dim, end_dim] 闂備礁鎲￠悧妤€顪冮挊澹?
        shape = tuple(int(s) for s in self._elem.shape)
        ndim = len(shape)
        if ndim == 0:
            # 闂備礁鎼粔鏉懨洪銏犻棷?flatten 闂備礁鎲￠懝鍓ц姳閼测晜瀚婚柣鏂挎憸閳绘棃鏌嶈绾惧ジ鏌熼悙顒傛И闂?1
            res = mnp.reshape(self._elem, (1,))
            out = self._env.ms2t_iso(res)
            if self._requires_grad:
                out._requires_grad = True
            return out

        start = int(start_dim)
        end = int(end_dim)
        if start < 0:
            start += ndim
        if end < 0:
            end += ndim

        start = max(0, min(start, ndim - 1))
        end = max(0, min(end, ndim - 1))
        if end < start:
            # 濠?PyTorch 闂佽崵鍋炵粙鎴炵附閺冨倹瀚婚柣鏂挎憸閳绘棃鏌嶈閸ゅ﹪寮堕崼婵嗏挃缂佹劖顨堢槐鎺斾沪閼恒儲鍎撻柣蹇撶箲閳锋帞绱撻崼銏犘ラ柣鐔哥箞閺岋繝鍩€椤掑嫭鍋￠柡澶庢硶缁夘噣鎮峰鍡楃劷闁搞劎绮幈?
            out = self._env.ms2t_iso(self._elem)
            if self._requires_grad:
                out._requires_grad = True
            return out

        flat_dim = 1
        for s in shape[start : end + 1]:
            flat_dim *= s
        new_shape = shape[:start] + (flat_dim,) + shape[end + 1 :]
        res = mnp.reshape(self._elem, new_shape)
        out = self._env.ms2t_iso(res)
        if self._requires_grad:
            out._requires_grad = True
        return out

    # ========= 闂備胶纭堕弲婵嬪磿閵堝拑鑰块柟娈垮枤娑撳秵淇婇妶鍕妽闂佽В鏅犲鍫曞煛閸屾艾顫庨梺浼欑到椤嘲顕ｉ妸鈺婃晬婵炴垶顭囧Σ?=========
    def _binary_op(self, other, ms_op, op_name=None):
        """
        闂傚倷鐒﹂惃鎴︽煛娴ｉ潧鈧牜绮嬪鍥︽勃闁芥ê顦粭姘舵煛婢跺棙娅嗛柛鏃€顨婇幃楣冩嚒閵堝嫮鍓ㄦ繛杈剧悼閻℃柨螞閸涘瓨鐓ユ繛鎴灻〃娆忊攽閻愬弶鍠橀柟顔荤矙閸╁牓寮扮涵涔⊿pore缂傚倷鑳舵慨鐢告煟閳╁啰鎳囩€规洜鍏樻俊鎼佸Ψ閵夛附娈介梻鍌欑婵¤偐绱掗崡鐐靛煟闁哄苯鐭佺粻娑欐償閿濆洦鍟伴梺鑽ゅС缁躲倗妲愰弴銏″仼濠电姵鑹捐繚?
        闂佽崵濮抽悞锕€顭垮Ο鑲╃鐎广儱顦粻鑲┾偓骞垮劚鐎氼喚绮欐繝鍥ㄧ厱婵☆垳鍎らˉ婊呮喐閹峰苯鐓愮紒鍌涘浮婵＄兘濡堕崶锝嗘櫃 backward 闂備礁鎼崯顐︽偉婵傜闂紒?forward 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閺咁剟鏌涢顒傛偧闁绘柨鎳愮槐?闂備焦瀵х粙鎴︽煃?
        """
        # 闂佽崵鍠愰悷杈╁緤閻ｅ备鍋撻崹顐劷闁逞屽墴濞佳冿耿闁稁鏁傞梺缁橆焾椤曆冣枍?/ 闂備礁鎼粔鏉懨洪銏犻棷婵炲樊浜濋弲顒勬倶閻愯泛袚闁哄懎銈稿娲箵閹烘梻顔囬梺鍛婅壘椤戝洭鍩€?PyTorch / NumPy / Python 闂備礁鎲￠…鍥窗閹捐鏋侀柟鎯у鐏忕敻鎮归崶顏勭毢闁?
        other_tensor = None
        if isinstance(other, Tensor):
            other_elem = other._elem
            other_tensor = other
        elif isinstance(other, ms_Tensor):
            other_elem = other
        elif isinstance(other, torch.Tensor):
            # 濠?PyTorch Tensor 闂佸搫顦遍崕鎰板礈濮樿泛鍨?MindSpore Tensor
            other_elem = ms_Tensor(other.detach().cpu().numpy())
        elif isinstance(other, np.ndarray):
            other_elem = ms_Tensor(other)
        else:
            # Python 闂備礁鎼粔鏉懨洪銏犻棷婵炲樊浜滅粻锝夋煛瀹擃喖鍟抽澶愭煛婢跺苯鍓遍柛鎾磋壘閻ｇ兘鎳犻钘変壕闁汇垻鏁婚幐?
            other_elem = ms_Tensor(other)

        res = ms_op(self._elem, other_elem)
        # 缂傚倸鍊烽悞锕傚箰婵犳碍鍊跺鑸靛姇閸欏﹥銇勯弽銊ь暡闁稿骸锕濠氬炊閿濆懍澹曢梺鑽ゅ枑濞叉垿鎮為敃鍌︾稏闁?
        result_requires_grad = bool(self._requires_grad) or (
            isinstance(other, Tensor) and bool(other._requires_grad)
        )

        # 闂佽绻愮换鎴犳崲閸℃稒鍎婄€?MindSpore 闂佽绻掗崑娑㈠磹閸噮鐒藉ù鍏兼綑閸愨偓闂佹悶鍎遍弫?requires_grad闂備焦瀵х粙鎴︽偋閹邦喒鍋撳銉ョ伈鐎规洩缍侀、娑橆煥閸曨剚顓归梻?
        if result_requires_grad and not isinstance(res, Parameter):
            try:
                if hasattr(res, "requires_grad"):
                    res.requires_grad = True
            except (AttributeError, TypeError):
                pass

        result = self._env.ms2t_iso(res)
        if result_requires_grad:
            result._requires_grad = True

        # 闂佽崵濮抽悞锕€顭垮Ο鑲╃鐎广儱顦粻鑲┾偓骞垮劚鐎氼喚绮欐繝鍥ㄧ厱婵☆垳鍎らˉ婊呮喐?
        if result_requires_grad:
            try:
                from torch4ms.autograd.graph_tracker import get_computation_graph

                graph = get_computation_graph()
                inputs = [self]
                if other_tensor is not None:
                    inputs.append(other_tensor)
                else:
                    inputs.append(other_elem)
                op_name_final = (
                    op_name
                    or (ms_op.__name__ if hasattr(ms_op, "__name__") else str(ms_op))
                )
                graph.record_operation(op_name_final, ms_op, tuple(inputs), result)
            except Exception:
                # 闂佽崵濮抽悞锕€顭垮Ο鑲╃鐎广儱妫楃欢鐐哄级閸╂寧娲栭埥澶愬箻瀹曞泦銏犫攽閸屾稓澧电€规洦鍋勯濂稿幢閳轰礁螚闂佹眹鍨洪崯鐐差熆瑜忛弲顐﹀箖?
                pass

        return result

    def __add__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.add, op_name="add")

    def __radd__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.add, op_name="add")

    def __sub__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.sub, op_name="sub")

    def __rsub__(self, other):
        # arithmetic overload
        # 濠电偛鐡ㄩ崵搴ㄥ磹閺嵮呮殾闁告瑥顦禍婊堟煕濠靛棗顏痪鏉跨Ч閺屻劌鈽夊娌╡r - self == -(self - other)闂備焦瀵х粙鎴︽儗娴ｇ儤宕查柡宥庡幗閻撳倻鈧厜鍋撻柍褜鍓欑叅闁秆勵殔缁犳娊鏌曟竟顖氬濞?MindSpore sub 闂備礁鎲￠悷銉х矓閹绢喖绠栨繝濠傛噺婵ジ鏌ㄥ☉妯侯伀闁?
        if isinstance(other, Tensor):
            return other._binary_op(self, ops.sub, op_name="sub")
        return self._binary_op(other, lambda a, b: ops.sub(b, a), op_name="sub")

    def __mul__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.mul, op_name="mul")

    def __rmul__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.mul, op_name="mul")

    def __truediv__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.div, op_name="div")

    def __rtruediv__(self, other):
        # arithmetic overload
        if isinstance(other, Tensor):
            return other._binary_op(self, ops.div, op_name="div")
        return self._binary_op(other, lambda a, b: ops.div(b, a), op_name="div")

    def __floordiv__(self, other):
        # arithmetic overload
        return self._binary_op(other, ops.floor_div)

    def __rfloordiv__(self, other):
        # arithmetic overload
        if isinstance(other, Tensor):
            return other._binary_op(self, ops.floor_div)
        return self._binary_op(other, lambda a, b: ops.floor_div(b, a))

    def __pow__(self, other):
        # arithmetic overload
        if not isinstance(other, (Tensor, ms_Tensor, torch.Tensor, np.ndarray)):
            try:
                other = ms_Tensor(float(other), dtype=self._elem.dtype)
            except Exception:
                pass
        return self._binary_op(other, ops.pow)

    def __rpow__(self, other):
        # arithmetic overload
        if isinstance(other, Tensor):
            return other._binary_op(self, ops.pow)
        if not isinstance(other, (ms_Tensor, torch.Tensor, np.ndarray)):
            try:
                other = ms_Tensor(float(other), dtype=self._elem.dtype)
            except Exception:
                pass
        return self._binary_op(other, lambda a, b: ops.pow(b, a))

    # 婵犳鍣徊鎯涙担鐑橆偨婵犻潧娲︽禍銈夋煙閻楀牊鐦撻梻浣瑰缁嬫垿鎯屾担鐑樺床闁硅揪绠戦悙濠囨煟閹邦垰鐨洪梺?Tensor
    def __eq__(self, other):
        return self._binary_op(other, ops.equal)

    def __ne__(self, other):
        return self._binary_op(other, ops.not_equal)

    def __lt__(self, other):
        return self._binary_op(other, ops.less)

    def __le__(self, other):
        return self._binary_op(other, ops.less_equal)

    def __gt__(self, other):
        return self._binary_op(other, ops.greater)

    def __ge__(self, other):
        return self._binary_op(other, ops.greater_equal)

    def __getitem__(self, key):
        # Avoid falling back to wrapper-subclass meta indexing behavior.
        return self._env.dispatch(torch.Tensor.__getitem__, args=(self, key), kwargs={})

    def __setitem__(self, key, val):
        meta_fallback_hit = False

        def _view_to_ms_tensor(x):
            try:
                from torch4ms.view import View
                if isinstance(x, View):
                    return x.ms()
            except Exception:
                pass
            return None

        def _to_ms_index(x):
            nonlocal meta_fallback_hit
            view_ms = _view_to_ms_tensor(x)
            if view_ms is not None:
                return view_ms
            if isinstance(x, Tensor):
                return x._elem
            if isinstance(x, ms_Tensor):
                return x
            if isinstance(x, torch.Tensor):
                with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                    if bool(getattr(x, "is_meta", False)):
                        meta_fallback_hit = True
                        shape = tuple(int(s) for s in x.shape)
                        if x.dtype == torch.bool:
                            return ms_Tensor(np.zeros(shape, dtype=np.bool_))
                        return ms_Tensor(np.zeros(shape, dtype=np.int64))
                    return ms_Tensor(x.detach().cpu().numpy())
            if isinstance(x, tuple):
                return tuple(_to_ms_index(v) for v in x)
            if isinstance(x, list):
                return [_to_ms_index(v) for v in x]
            if isinstance(x, slice):
                return slice(_to_ms_index(x.start), _to_ms_index(x.stop), _to_ms_index(x.step))
            if isinstance(x, np.ndarray):
                return ms_Tensor(x)
            return x

        def _to_ms_value(x):
            nonlocal meta_fallback_hit
            view_ms = _view_to_ms_tensor(x)
            if view_ms is not None:
                return view_ms
            if isinstance(x, Tensor):
                return x._elem
            if isinstance(x, ms_Tensor):
                return x
            if isinstance(x, np.ndarray):
                return ms_Tensor(x)
            if isinstance(x, torch.Tensor):
                with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                    if bool(getattr(x, "is_meta", False)):
                        meta_fallback_hit = True
                        shape = tuple(int(s) for s in x.shape)
                        np_dtype = np.float32
                        if x.dtype in (torch.int64, torch.long):
                            np_dtype = np.int64
                        elif x.dtype in (torch.int32,):
                            np_dtype = np.int32
                        elif x.dtype == torch.bool:
                            np_dtype = np.bool_
                        return ms_Tensor(np.zeros(shape, dtype=np_dtype))
                    return ms_Tensor(x.detach().cpu().numpy())
            return x

        key = _to_ms_index(key)
        val = _to_ms_value(val)

        def _to_numpy_index(x):
            view_ms = _view_to_ms_tensor(x)
            if view_ms is not None:
                arr = view_ms.asnumpy()
                if arr.shape == ():
                    return arr.item()
                return arr
            if isinstance(x, Tensor):
                return x._elem.asnumpy()
            if isinstance(x, ms_Tensor):
                arr = x.asnumpy()
                if arr.shape == ():
                    return arr.item()
                return arr
            if isinstance(x, tuple):
                return tuple(_to_numpy_index(v) for v in x)
            if isinstance(x, list):
                return [_to_numpy_index(v) for v in x]
            if isinstance(x, slice):
                return slice(_to_numpy_index(x.start), _to_numpy_index(x.stop), _to_numpy_index(x.step))
            return x

        def _to_numpy_value(x):
            view_ms = _view_to_ms_tensor(x)
            if view_ms is not None:
                return view_ms.asnumpy()
            if isinstance(x, Tensor):
                return x._elem.asnumpy()
            if isinstance(x, ms_Tensor):
                return x.asnumpy()
            if isinstance(x, torch.Tensor):
                with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                    if bool(getattr(x, "is_meta", False)):
                        shape = tuple(int(s) for s in x.shape)
                        return np.zeros(shape, dtype=np.float32)
                    return x.detach().cpu().numpy()
            return x

        # MindSpore Tensor setitem is not stable for advanced/slice assignment on all versions.
        # Use NumPy round-trip for compatibility-first semantics.
        try:
            base_np = self._elem.asnumpy()
            np_key = _to_numpy_index(key)
            np_val = _to_numpy_value(val)
            base_np[np_key] = np_val
            self._elem = ms_Tensor(base_np, dtype=self._elem.dtype)
        except ValueError as e:
            if meta_fallback_hit and "indices out of range" in str(e):
                return
            raise

    def __hash__(self):
        return id(self)

    def type_as(self, other):
        # 缂備焦鍎抽弸娆戠磼缂佹﹩鍔憈her闂備礁鎼€氼噣寮婚弶鍒祍or缂傚倷绶氶幃?
        if not isinstance(other, Tensor):
            raise TypeError(f"Expected Tensor, got {type(other).__name__}")
        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墯閸庡孩銇勯弮鍌涙珪闁搞劌銈搁弻鈩冩媴閸濆嫷鏆悗瑙勬尫閼冲爼鎮崜褎瀚氶柤纰卞厴閸嬫捇鎮滈悾灞界ウ闂佸搫鐗撳褔鍩㈣箛娑欑厽?MindSpore cast
        target_ms_dtype = other._elem.dtype
        return self._env.ms2t_iso(ops.cast(self._elem, target_ms_dtype))

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        """
        PyTorch闂備焦鐪归崝宀€鈧凹鍓熷畷瑙勬償閵娿儳鐓戦梺鐟邦嚟閸嬬偟鑺卞鑸电厱闁圭儤娲樼涵楣冩煕濞嗗繑顥㈢€规洩缍侀弫鎰板炊瑜岄崠鏍⒑閹稿海鈽夐柡鍫墮閻ｇ兘鎮㈤崗鐓庢閻庣懓瀚伴崑濠囧吹閻樼鍋撻棃娑掓瀰闂侀潻绲惧浠嬪箚閸愵喖绀嬮柟顖涚懃闇?

        Args:
            func: 闂佽崵鍠愬ú鎴︽倿閿旇姤娅犻柣锝呮湰閸嬫鈧厜鍋撻柍褜鍓欓埢鎾诲箞閻庮櫄orch闂備礁鎲￠崹鍏兼叏閵堝姹?
            types: 闂備礁鎲￠悷銉╁磹瑜版帒姹查柣鏃囨鐏忕敻鎮归崶顏勭毢闁逞屽墰閸忔ê鐣峰顑╂棃宕熼埞鎯т壕?
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

        Returns:
            闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄥ€荤壕濂告煙閹屽殶濞?
        """
        # 闂備胶绮〃澶愭煟閿濆倹娅嗙€垫澘瀚板畷鐔煎磹閻庮晣it_tensor闂備胶鎳撻悘婵堢矓瀹曞洨绀?
        if func == torch.ops._c10d_functional.wait_tensor.default:
            return args[0]._env.dispatch(func, types, args, kwargs)
        # 闂備胶绮〃澶愭煟閿濆倹娅嗙€垫澘瀚板畷鐔煎磹閻庡當vice闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墛閺咁剛鈧厜鍋撻柛鎰典簽椤斿姊洪幖鐐插姢闁逞屽墯閻涱湳vateuseone闂佽崵濮抽悞锕傚磿閹跺壙?
        if func == torch.ops.prim.device.default:
            return torch.device('privateuseone', 0)
        # 缂備焦鍎抽弸娆戠磼缂佹ê鍝虹€规洜鍏橀崺锟犳儍娑旂h4ms闂備胶绮划鐘诲垂娴兼番鈧倿濡搁敂閿灃濡炪倖鎸荤换鍌炲煝韫囨稒鐓?
        raise AssertionError(
            'torch4ms Tensors can only do math within the torch4ms environment.'
            'Please wrap your code with `with torch4ms.default_env()` or '
            'call torch4ms.enable_globally() before.')

    def detach(self):
        # MindSpore濠电偞鍨堕幖鈺呭储閻戞绠鹃柛銉墯閸嬨劑鏌嶉搹瑙勵槯op_gradient闂備礁鎼崐鐣岀棯?
        detached_elem = ops.stop_gradient(self._elem)
        return Tensor(detached_elem, self._env, requires_grad=False)

    @property
    def grad_fn(self):
        """Get the gradient function from MindSpore Tensor (if available)."""
        if hasattr(self._elem, "grad_fn"):
            return self._elem.grad_fn
        return None

    @property
    def requires_grad(self):
        """Get requires_grad status."""
        # torch4ms side flag is the source of truth for autograd.backward gating.
        # Some MindSpore objects may expose requires_grad=False even though we want grads.
        if bool(getattr(self, "_requires_grad", False)):
            return True
        if hasattr(self._elem, "requires_grad"):
            try:
                return bool(self._elem.requires_grad)
            except Exception:
                pass
        return False

    @requires_grad.setter
    def requires_grad(self, value):
        """Set requires_grad status."""
        with torch._C.DisableTorchFunction():
            object.__setattr__(self, "_requires_grad", bool(value))
        if hasattr(self._elem, "requires_grad"):
            try:
                self._elem.requires_grad = bool(value)
            except Exception:
                pass

    @property
    def grad(self):
        """Get the gradient tensor."""
        # Prefer explicitly accumulated grad
        if getattr(self, "_t4ms_grad", None) is not None:
            return self._t4ms_grad
        # Fallback to MindSpore Tensor's grad if it exists
        if hasattr(self._elem, "grad") and self._elem.grad is not None:
            return Tensor(self._elem.grad, self._env, requires_grad=False)
        return None

    @grad.setter
    def grad(self, value):
        """Set the gradient tensor."""
        if value is not None and not isinstance(value, Tensor):
            if isinstance(value, ms_Tensor):
                value = Tensor(value, self._env, requires_grad=False)
            else:
                value = Tensor(ms_Tensor(value), self._env, requires_grad=False)
        with torch._C.DisableTorchFunction():
            object.__setattr__(self, "_t4ms_grad", value)
        # Try to also mirror onto MindSpore Tensor if supported
        if hasattr(self._elem, "grad"):
            try:
                self._elem.grad = value._elem if value is not None else None
            except Exception:
                pass

    def backward(
        self,
        gradient=None,
        retain_graph=False,
        create_graph=False,
        inputs=None,
        forward_fn=None,
        module=None,
    ):
        """
        Computes gradients via torch4ms.autograd.backward (MindSpore GradOperation path).
        """
        from torch4ms.autograd import backward as _ms_backward

        _ms_backward(
            self,
            grad_tensors=gradient,
            retain_graph=retain_graph,
            create_graph=create_graph,
            inputs=inputs,
            forward_fn=forward_fn,
            module=module,
        )

    def numpy(self) -> np.ndarray:
        return self._elem.asnumpy()

    def clone(self, *args, **kwargs):
        copied = ms_Tensor(self._elem.asnumpy())
        return Tensor(copied, self._env, requires_grad=self.requires_grad)

    def __deepcopy__(self, memo):
        copied = self.clone()
        memo[id(self)] = copied
        return copied

    def mindspore(self) -> ms_Tensor:
        return self._elem
    
    def ms(self) -> ms_Tensor:
        """Alias for mindspore() for compatibility with View class."""
        return self._elem

    def torch(self) -> "Tensor":
        # 闂備線娼婚懙褰掑垂椤х棴dSpore闂佽楠稿﹢閬嶅磻閻旇偐宓侀柛銉ｅ妿閳绘梹銇勯幘鍗炲缂佲偓婢舵劕绾ч柍鍝勫€婚幊鍐煟閵婏絽鐏繛鐓庮煼瀵剟骞愭惔锝庢К濠电偞鍨堕幐鎾磻閹炬枼妲堥柟鍨暕缁ㄥ鏌涘顒夊剳闁逞屽墰閹虫挸锕㈤崡鐐╂灁闁瑰瓨绻堥幃鈺冩嫚閸欏浠?
        return self._env.ms2t_copy(self.mindspore())

    @property
    def dtype(self):
        # 闂佸搫顦弲婊堝蓟閵娿儍?PyTorch dtype闂備焦瀵х粙鎴炵附閺冨倻鐭氶柤鍝ユ暩椤?fallback 闂?PyTorch 闂備礁鎼崯顐︽偉婵傜鐒靛ǎ鍥閹?isinstance(dtype, torch.dtype) 缂傚倷鐒︾粙鎴炪亜閵夈儲鍤囩€?
        return mappings.ms2t_dtype(self._elem.dtype)

    def dim(self):
        return self.ndim

    @property
    def device(self):
        # 闂佸搫顦弲婊堝蓟閵娿儍?PyTorch 闂備礁鎲￠悷顖炲垂閻㈠憡鍎婇柟杈剧畱缁€鍡樸亜閹扳晛鈧牠鎮?torch.device闂備焦瀵х粙鎴︽偋閸℃稒鍎嶇€规洘锚閳诲骸鈻庨幋鐙€妲撮梻浣瑰缁嬫垶绺介弮鍌滅煔闁煎摜鏁搁々?fallback 闂?TensorMeta 缂傚倷鐒︾粙鎴︽煃瑜屾禍銏㈢磼?torch.device(device) 闂備礁鎼粙鍕崲濠靛鍋?
        _ms_dev = str(self._elem.device).upper()
        if _ms_dev.startswith("CPU"):
            return torch.device("cpu")
        if _ms_dev.startswith("GPU"):
            idx = 0
            if ":" in _ms_dev:
                idx = int(_ms_dev.split(":")[-1])
            return torch.device("cuda", idx)
        return torch.device("cpu")

    @property
    def data(self):
        logger.warning("In-place to .data modifications might have different behavior in MindSpore")
        return self

    @data.setter
    def data(self, other):
        if isinstance(other, Tensor):
            self._elem = other._elem
        elif isinstance(other, ms_Tensor):
            self._elem = other
        elif isinstance(other, View):
            self._elem = other.ms()
        elif isinstance(other, torch.Tensor):
            with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                self._elem = ms_Tensor(other.detach().cpu().numpy())
        elif hasattr(other, "_elem") and isinstance(other._elem, ms_Tensor):
            self._elem = other._elem
        else:
            self._elem = ms_Tensor(np.asarray(other))

    def apply_mindspore(self, ms_function, *args, **kwargs):
        """
        闂備線娼荤拹鐔煎礉瀹€鍕埞闁圭虎鍠楅悞楣冩煃椤撶喐歇ndSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬬紒瀣槹缁绘繈宕掑鍐殧闂備胶鍎甸幊鍥垂椤х棴dSpore闂備礁鎲￠崹鍏兼叏閵堝姹?

        Args:
            ms_function: 闂佽崵鍠愬ú鎴犵矆娴ｉ缚濮抽柡灞诲劜閸嬨劑鏌曟繛褍瀚弳鐕ndSpore闂備礁鎲￠崹鍏兼叏閵堝姹?
            *args: 濠电偟顥愰崑鎰箾閳ь剟鏌嶈缁椦呯磼椤旂偓顎瀒ndSpore闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閸庡秹鏌涢弴鐘樸垻绱撻崒姘灓闁哥姵鐗曢锝咁嚕?
            **kwargs: 濠电偟顥愰崑鎰箾閳ь剟鏌嶈缁椦呯磼椤旂偓顎瀒ndSpore闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閸庡秹鏌涢弴鐐电☉闂傚倷鐒﹂娆撳窗閺嶎厽鍋ょ憸鏂跨暦閿濆纾兼繛鎴炵懄椤?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙絿婀渙rch4ms.Tensor缂傚倸鍊烽悞锕傚箰婵犳碍鍊?
        """
        # 闂備線娼荤拹鐔煎礉瀹€鍕埞闁圭虎鍠楅悞楣冩煃椤撶喐歇ndSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬬紒瀣槹缁绘繈宕ㄩ娑卞晙闂備浇顕ф俊濂告煕閵堝鎲剧€?
        res = ms_function(self._elem, *args, **kwargs)
        # 闂佽绻愮换鎰涘☉姘灊闁靛ň鏅涢崙鐘崇節婵犲倹顥炵紒渚囧櫍閺岀喖鐛崹顔句患濠电偛寮跺鐨乺ch4ms.Tensor
        return self._env.ms2t_iso(res)

    def apply_mindspore_(self, ms_function, *args, **kwargs):
        self._elem = ms_function(self._elem, *args, **kwargs)
        return self

    def tolist(self):
        return self._elem.asnumpy().tolist()

    def sum(self, dim=None, keepdim=False, dtype=None):
        """
        闂佽崵濮崇欢銈囨閺囥垺鍋╅悹鍥ㄧ叀閹晝鎷犻崣澶樹画闂備焦鐪归崝宀€鈧凹鍓熼獮蹇斿鐎涙ɑ娅栭梺鍓插亝缁诲嫰寮妸鈺傚仯濞撴艾锕︾壕鍧楁煟閿濆拋鐓肩€规洖鐖奸獮鎴﹀箛闂堟稒鏆柣鐔哥矌婢ф煤閳哄啯顫曟繝闈涱儐閸嬨劑鏌曟繛鍨偓妤呮嚌?backward 闂傚倷鐒﹁ぐ鍐矓鐎靛摜纾?forward闂備焦瀵х粙鎴︽煃?
        """
        if dim is not None:
            reduce_sum_op = ops.ReduceSum(keep_dims=keepdim)
            res = reduce_sum_op(self._elem, axis=dim)
        else:
            reduce_sum_op = ops.ReduceSum(keep_dims=keepdim)
            res = reduce_sum_op(self._elem)

        if dtype is not None:
            from torch4ms.ops import mappings as _mappings

            if dtype in _mappings.TORCH_DTYPE_TO_MINDSPORE:
                res = res.astype(_mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])

        if self._requires_grad and not isinstance(res, Parameter):
            try:
                if hasattr(res, "requires_grad"):
                    res.requires_grad = True
            except (AttributeError, TypeError):
                pass

        result = self._env.ms2t_iso(res)
        if self._requires_grad:
            result._requires_grad = True

        if self._requires_grad:
            try:
                from torch4ms.autograd.graph_tracker import get_computation_graph

                graph = get_computation_graph()

                def sum_op(x):
                    if dim is not None:
                        return reduce_sum_op(x, axis=dim)
                    return reduce_sum_op(x)

                graph.record_operation("sum", sum_op, (self,), result)
            except Exception:
                pass

        return result

    def max(self, dim=None, keepdim=False):
        # Keep PyTorch behavior: no dim -> scalar; with dim -> (values, indices)
        if dim is None:
            # MindSpore ops.max returns (value, index) when axis is omitted.
            # PyTorch Tensor.max() with no dim should return only scalar value.
            return self._env.ms2t_iso(mnp.amax(self._elem))
        values, indices = ops.max(self._elem, axis=dim, keep_dims=keepdim)
        return self._env.ms2t_iso(values), self._env.ms2t_iso(indices)

    def min(self, dim=None, keepdim=False):
        if dim is None:
            # MindSpore ops.min returns (value, index) when axis is omitted.
            # PyTorch Tensor.min() with no dim should return only scalar value.
            return self._env.ms2t_iso(mnp.amin(self._elem))
        values, indices = ops.min(self._elem, axis=dim, keep_dims=keepdim)
        return self._env.ms2t_iso(values), self._env.ms2t_iso(indices)


def debug_accuracy(func, args, kwargs, current_output):
    """
    闂佽崵濮撮鍛村疮閹惰姤鍎婇柣銈傛澓Torch闂備礁鎲＄划瀹╪dSpore缂傚倸鍊烽悞锕傚箰婵犳碍鍊跺鑸靛姈閸庡秹鏌涢弴鐘插珟闂佺澹堥幓顏嗙不閹存惊鐔哥節?

    婵犳鍣徊鎯涙担鐑橆偨婵犳洖鍓歍orch闂備礁鎲￠…鍥窗閹捐鏋侀柟鎹愵嚙缁犮儳鎲搁幋锔衡偓渚€骞嬮敃鈧浠嬫倵閸︻厾锟ch4ms闂備礁婀遍悷鎶藉幢閳哄倹鏉哥紓鍌氬€烽悞锕傚箰婵犳碍鍊跺璺侯儑閳绘洟鎮楅敐蹇曞惞闂備焦鐪归崝宀€鈧凹鍙冨鎶芥偄閻撳海锛欓梺缁樻尭鐎涒晠鍩㈤弴鐘亾闂堟稐鍠婄紓浣介哺缁诲牓骞冩禒瀣╅柕鍫濇穿婢规ɑ淇婇妶鍥㈤柣顓濈窔閹焦寰勭€ｎ偄顫″銈嗗笂缁€浣规償婵犲洦鐓熼柕濞垮劚椤忊晠鏌涢敐鍡楀幑濡炪倖妫佽闁稿鎹侀ˇ浼存煃?

    Args:
        func: PyTorch闂備礁鎲￠崹鍏兼叏閵堝姹?
        args: 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚帶閻鏌涚仦鍓р姇婵?
        kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?
        current_output: torch4ms闂備礁婀遍悷鎶藉幢閳哄倹鏉搁梻浣圭湽閸斿瞼鈧凹鍠氶崚鎺楀Ω閳轰礁鍤?

    Returns:
        bool: 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞瀹€鈧壕濂告煙閹屽殶濞存粠鍨堕弻娑㈡晜閸濆嫬顬堝銈嗘⒐閸旀瑥顫忔禒瀣疀闁伙箓浜堕弻娑㈠Ψ閿旂晫绋囬梺鍝ュ仦閹稿啿鐣峰顑芥瀻闁圭儤姊婚澶愭⒑閹肩偛鍔滈柤鏉垮厫ue闂備焦瀵х粙鎴︽嚐椤栫偛绠氬〒姘ｅ亾鐎规洘鑹鹃埢搴ㄥ箳閺冨偆鍞归梻浣规偠閸庢彃螖缁屽〈se
    """
    args_torch, kwargs_torch, out_torch = torch_pytree.tree_map_only(
        torch.Tensor, lambda x: x.torch(), (args, kwargs, current_output))

    with torch._C.DisableTorchFunction():
        if "device" in kwargs_torch:
            kwargs_torch["device"] = "cpu"  # do the torch native for comparison
        expected_out = func(*args_torch, **kwargs_torch)

    flattened_current_out, _ = torch_pytree.tree_flatten(out_torch)
    flattened_expected_out, _ = torch_pytree.tree_flatten(expected_out)

    for ex, real in zip(flattened_expected_out, flattened_current_out):
        if isinstance(ex, torch.Tensor) and ex.dtype != real.dtype:
            ex = ex.to(real.dtype)
        try:
            if isinstance(ex, torch.Tensor) and not torch.allclose(
                    ex, real, atol=1e-3, equal_nan=True):
                import pdb

                pdb.set_trace()
        except:
            import pdb

            pdb.set_trace()

    return True


def _make_debug_msg(is_dispatch, log_args, func, args, kwargs):
    """
    闂備焦鐪归崹濠氬窗閹版澘鍨傛慨妯块哺鐎氼剟鏌涢幇顓夛箑鈹戦悙鏉戠仴闁绘锕ョ€靛ジ宕ㄩ妤€浜炬繛鎴炵懇椤㈡牗鎷呴崷顓涙灃?

    闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙閸愨偓闂佺粯鎸稿ù椋庢兜閳ь剟姊洪崨濠勫闁绘绮岄埢鎾诲箣閻樺啿顏╅梺鍛婂姈绗戝┑鐑囩到濞茬娀宕滃┑鍥ь嚤闁告稑鐡ㄩ弲顒勬倶閻愯埖顥夐柣锕€鐖奸弻娑橆潩閻撳簼绨婚梺鎼炲€濇禍璺侯嚕椤愶箑绾ч柟绋块閳ь剙纾槐鎺撳緞鎼达紕鍔烽梺閫炲拋妲悗娈垮枛閺嬩線鏌熼悽鍛婄厱闁靛鍎甸獮蹇涘箯鐏炶姹楅梺闈涚箞閸ㄥ湱鐟х紓鍌欑劍缁嬫垵菐閸パ嶈含妤犵偘绶氶、娑樜熷畡棰佸?

    Args:
        is_dispatch: 闂備礁鎼€氱兘宕规导鏉戠畾濞达絽婀遍埢鏃堟煕濠靛棗顏╅柣搴☆煼閺屾稑鈻庨幇顒備桓闁煎灈鏅濋埀?
        log_args: 闂備礁鎼€氱兘宕规导鏉戠畾濞达絿鍎ゆ刊濂告煛婢跺孩纭剁紒澶婃健閺屾稑鈻庤箛鎾亾瑜版帒姹查柣鏃傚劋鐎氭岸鏌ㄩ弮鍥棄闁?
        func: 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囥€€閸嬫捇鎮介悽鍛婂瘶?
        args: 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚帶閻鏌涚仦鍓р姇婵?
        kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

    Returns:
        str: 闂備礁鎼粔鍫曞储瑜忓Σ鎰版晸閻樿尙顦遍梺鍝勭Ф閺嗙娀鏌ｉ悩宸剰闁哥喐濞婇幆渚€鍩ユ径鎰唶闁绘柨澧庣粈鈧?
    """

    def _display(a):
        if isinstance(a, torch.Tensor):
            return f"Tensor of {type(a)}: {a.dtype}{a.shape}"
        elif isinstance(a, ms_Tensor):
            return f"MindSpore Tensor of {type(a)}: {a.dtype}{a.shape}"
        else:
            return str(a)

    kwargs = kwargs or {}
    title = "DISPATCH" if is_dispatch else "FUNCTION"
    args_msg = "args: " + ",".join(_display(a) for a in args) if log_args else ""
    kwargs_msg = ("kwargs: " +
                  ",".join(f"{key}: {_display(a)}" for key, a in kwargs.items())
                  if log_args else "")
    return f"{title}: {_name_of_func(func)} {args_msg} ~ {kwargs_msg}"


class XLAFunctionMode(torch.overrides.TorchFunctionMode):
    """
    torch4ms闂備焦鐪归崝宀勫吹椤︾兗orch闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囧仱閻旂厧鐏崇€规洖娲ㄩ、鍛磽?

    闂備浇顕ф俊铏圭磼閵娿儳顔嗛梺鎸庢濡嫰鎮炴繝姘厱婵犲﹤鍟崇€氱増銇勯敂瑙勬珚闁诡喖鐖煎畷顐﹀级閻滃rch闂備焦鐪归崝宀€鈧凹鍓熷畷鐢告焼瀹ュ懏鐎梺鐟板槻閻厧鈻撻崼鏇熺厽闁靛繆鏅濋崢婊呯磼鏉堛劎绠橀柍褜鍓欏﹢閬嶅磻閻旇偐宓侀柛銏℃妧Torch闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚帶缁€鍡涙煟瑜庡Σ绯縟spore闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閸庡秹鏌涢弴鐘仏闂備胶顢婇鏍ь焽閸ф鐒?
    缂傚倸鍊风紞鈧柛鏇ㄥ亰閺屻倖顦版惔锛勬啨yTorch闂備焦鐪归崝宀勫吹閻柛chFunctionMode濠电偛顕慨浼村磿閼碱兘鍋撳銉モ偓婵嬬嵁鐎ｎ噮鏁傞柛鏇ㄥ亜娴煎酣鏌ｈ箛鏇炰汗闁稿鎹囬弻娑㈠箣閿濆憛鎾绘煛閸℃瑥鏋旈柟濂夊亰瀹曟﹢寮宠箛娑欑厪?

    Args:
        env: Environment闂佽楠稿﹢閬嶅磻濡吋顐介柕澶嗘櫆閺咁剛鈧厜鍋撻柛鎰典邯閹綊骞囬崜浣稿煂闂佹眹鍊曠€氭澘顫忔禒瀣窛闁伙綁浜堕弻鐔煎垂椤旀嫎锛勭磽瀹ュ棙鈷愭繛纰变邯椤㈡鎷呯粙璺ㄥ搸闂傚倷鐒﹂～妤冪磼?
    """

    def __init__(self, env):
        self.env = env

    def __torch_function__(self,
                           func,
                           types,
                           args=(),
                           kwargs=None) -> torch.Tensor:
        """
        PyTorch闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閻撱垽鏌嶆潪鎷屽厡闁硅棄绉归弻銊モ槈濡灝顏銈忚吂閺呯娀骞冮崼鏇炲耿婵☆垱妞介弻锟犲醇濠靛鐭楅煫鍥ㄦ磻濞岊亪鏌嶈閹檴Torch闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚劋鐎氼剟鏌涢幇顓燁吂

        Args:
            func: 闂佽崵鍠愬ú鎴︽倿閿旇姤娅犻柣锝呮湰閸嬫鈧厜鍋撻柍褜鍓欓埢鎾诲箞閻庮櫄orch闂備礁鎲￠崹鍏兼叏閵堝姹?
            types: 闂備礁鎲￠悷銉╁磹瑜版帒姹查柣鏃囨鐏忕敻鎮归崶顏勭毢闁逞屽墰閸忔ê鐣峰顑╂棃宕熼埞鎯т壕?
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙綁浜堕幃瑙勭瑹婵犲嫮锛熼梺浼欑秬瀹曠數妲愰幒妤€绠婚悗鐢告櫜閸?
        """
        message = f"FUNCTION: {_name_of_func(func)}"
        if self.env.config.debug_print_each_op_operands:
            message = message + "f"
        message = _make_debug_msg(False,
                                  self.env.config.debug_print_each_op_operands,
                                  func, args, kwargs)
        with log_nested(self.env, message):
            try:
                return self.env.dispatch(func, types, args, kwargs)
            except OperatorNotFound:
                pass
            # backward 濠电偞鍨堕幐鍝ョ矓閻戣棄绀?fallback闂備焦瀵х粙鎴︽偋閹邦優褰掑幢濞戞顔夐梺闈涚箳婵敻宕愰悽鍛婄厽?tensor 闂備礁鎼崯鐗堟叏妤ｅ喚鏁囬柛婵勫劤娑撳秵淇婇妶鍌氫壕濠电偛鐡ㄩ敃銏ゅ极瀹ュ棗绶炴繛鎴炴皑椤︻噣妫呴銏℃悙闁硅櫕锕㈡俊纾嬬疀閺囩喎鐨?torch4ms autograd
            if _name_of_func(func) == "backward" and args and isinstance(args[0], Tensor):
                args[0].backward(**(kwargs or {}))
                return None
            if _name_of_func(func) in (
                    "rot90"):  # skip rot90 with k%4==0 due to no change
                if len(args) >= 2 and type(args[1]) == int:
                    if (args[1]) % 4 == 0:
                        return args[0]
            # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顓奸梺鍛婄懀閸庢娊鎮峰┑瀣厱闁圭儤鏌ㄩ。濂告煙婵傚憡鏁遍柟宄版噹椤劑宕橀鍛钒闂備胶绮划灞炬償濠婂懏顫曟繝闈涚墔閻掑﹥绻濋棃娑冲姛婵″弶鎮傞弻?no_dispatch 濠电偞鍨堕幐鎼佹晝閿濆洨绠旈柛娑欐綑濡﹢鏌涢妷顖滅暢闁告﹩鍓熼幃鍦偓锝庝簻閺嗙喖鏌℃担闈涒偓婵嗙暦閵忋倖鍋勫┑鍌氼槹缂嶅繘姊洪崨濠傜伇濠殿喓鍊濆?
            # 闂佸搫顦弲婊堟偡閵夆晛鍌ㄩ柟瀵稿У婵?PyTorch 闂備礁鎲￠…鍥窗閹捐鏋侀柟鎹愵嚙缁€鍕煠閹帒鍔滄繛鍫ｆ硾椤法鎹勯崫鍕典紑闂?torch4ms.Tensor闂備焦瀵х粙鎴︽偋閸℃稏鈧懓顦圭€殿喚顭堥…銊╁礋椤掍焦顔囬梻浣哥秺閺呰尙娆㈤妶鍥潟?
            with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                try:
                    # 闂佽绻愮换鎴犳崲閸℃稒鍎婂ù?torch4ms.Tensor 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳绘棃鏌ｉ幋鐐嗘垿鎮甸鈧?torch.Tensor闂備焦瀵х粙鎴︽偋閸℃稏鈧懓顦圭€殿喚顭堥…銊╁醇閻斿墎甯涢梺鑽ゅ枑濞叉垹娆㈤妶鍥潟?
                    converted_args = []
                    for arg in args:
                        if isinstance(arg, Tensor):
                            converted_args.append(self.env.ms2t_copy(arg.mindspore()))
                        elif isinstance(arg, View):
                            converted_args.append(arg.torch())
                        else:
                            converted_args.append(arg)
                    converted_kwargs = {}
                    for k, v in (kwargs or {}).items():
                        if isinstance(v, Tensor):
                            converted_kwargs[k] = self.env.ms2t_copy(v.mindspore())
                        elif isinstance(v, View):
                            converted_kwargs[k] = v.torch()
                        else:
                            converted_kwargs[k] = v
                    result = func(*converted_args, **converted_kwargs)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞瀹€鈧壕濂告煙閹屽殶濞存粠鍨跺濠氬炊閿濆懍澹曢梺鑽ゅ枑濞叉垵霉閸ヮ灐褰掑幢濞戞顔夐梺闈涚箳婵數绮堥埀?torch4ms.Tensor闂備焦瀵х粙鎴炵附閺冣偓缁绘盯宕堕浣镐缓闂侀潧臎閸愵亞鏆板┑鐘媰閸愩劍娈哄┑鐐存綑濡繈鐛?
                    return result
                except Exception:
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞鐎ｎ偄顫″銈嗗笂缁€浣规償婵犲偆鐔嗛柟顖涘缁ㄥ潡鎮峰▎娆戠暤闁轰礁绉舵禒锕傚箚瑜旈弻?OperatorNotFound 闂佽崵濮崇拋鏌ュ疾濞嗘垹绠旈柛灞剧矆濞岊亪鏌涚仦鎯у毈婵℃煡浜堕弻?
                    raise OperatorNotFound(
                        f"Operator with name {_name_of_func(func)} has no lowering and cannot fallback to PyTorch native implementation"
                    )


class XLADispatchMode(torch_dispatch.TorchDispatchMode):
    """
    torch4ms闂備焦鐪归崝宀勫吹椤︾兗orch闂備礁鎲＄敮鎺懳涘Δ鍕╀汗闁稿本顕遍悢鐓庣伋鐎规洖娲ㄩ、鍛磽?

    闂備浇顕ф俊铏圭磼閵娿儳顔嗛梺鎸庢濡嫰鎮炴繝姘厱婵犲﹤鍟崇€氱増銇勯敂瑙勬珚闁诡喖鐖煎畷顐﹀级閻滃rch闂備焦鐪归崝宀€鈧凹鍓涢懞鍗炵暦閸ワ附鍕冮梺绋挎湰閼归箖鎮楁繝姘厱婵炲棙鍔曢悘锕傛煙婵傚憡鏁遍柟宄版噹椤劑骞囬缁㈡Х闂佽楠稿﹢閬嶅磻閻旇偐宓侀柛銏℃妧Torch闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墕缁€鍡涙煟瑜庡Σ绯縟spore闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墛閸庡秹鏌涢弴鐘仏闂備胶顢婇鏍ь焽閸ф鐒?
    缂傚倸鍊风紞鈧柛鏇ㄥ亰閺屻倖顦版惔锛勬啨yTorch闂備焦鐪归崝宀勫吹閻柛chDispatchMode濠电偛顕慨浼村磿閼碱兘鍋撳銉モ偓婵嬬嵁鐎ｎ噮鏁傞柛鏇ㄥ幒娴溿垽鏌ｈ箛鏇炰粶闁稿﹤顭烽幃楣冩嚒閵堝倸浜炬繛鎴炵懃婵矂鏌ｉ妸褍鏋涢柟顔荤矙婵℃悂鏁愰崒姘?

    Args:
        env: Environment闂佽楠稿﹢閬嶅磻濡吋顐介柕澶嗘櫆閺咁剛鈧厜鍋撻柛鎰典邯閹綊骞囬崜浣稿煂闂佹眹鍊曠€氭澘顫忔禒瀣窛闁伙綁浜堕弻鐔煎垂椤旀嫎锛勭磽瀹ュ棙鈷愭繛纰变邯椤㈡鎷呯粙璺ㄥ搸闂傚倷鐒﹂～妤冪磼?
    """

    def __init__(self, env):
        self.env = env

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        """
        PyTorch闂備礁鎲＄敮鎺懳涘Δ鍕╀汗闁稿瞼鍋為悡銏ゆ煃鏉炴媽鍏岄柟钘夌Ч閺屻劌鈽夊Ο鍨伃濡炪倧鑵归弲鐘诲箖閸洖骞㈡俊顖涙そ閺岋繝宕煎┑鍡忔灁闁硅京鈧櫄orch闂佸湱鍘ч悺銊ッ洪弽顓熷剳濞村吋娼欑粻鑲┾偓骞垮劚鐎氼喚绮?

        Args:
            func: 闂佽崵鍠愬ú鎴︽倿閿旇姤娅犻柣锝呮湰閸嬫鈧厜鍋撻柍褜鍓欓埢鎾诲箞閻庮櫄orch闂備礁鎲￠崹鍏兼叏閵堝姹?
            types: 闂備礁鎲￠悷銉╁磹瑜版帒姹查柣鏃囨鐏忕敻鎮归崶顏勭毢闁逞屽墰閸忔ê鐣峰顑╂棃宕熼埞鎯т壕?
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙綁浜堕幃瑙勭瑹婵犲嫮锛熼梺浼欑秬瀹曠數妲愰幒妤€绠婚悗鐢告櫜閸?
        """
        message = _make_debug_msg(True,
                                  self.env.config.debug_print_each_op_operands,
                                  func, args, kwargs)
        with log_nested(self.env, message):
            if isinstance(func, torch._ops.OpOverloadPacket):
                with self:
                    return func(*args, **kwargs)
            # Only functions under these namespaces will be intercepted
            if func.namespace not in (
                    "aten",
                    "_c10d_functional",
                    "torchvision",
                    "xla",
            ):
                return func(*args, **kwargs)
            return self.env.dispatch(func, types, args, kwargs)

def _name_of_func(func_or_name):
    """
    闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墮缁€鍕煠閹帒鍔滄繛鍫濈埣閺岋綁濡搁妷銉患闂佽鍠楀ú婊呭垝?

    濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褏顦╅梺鍏间航閸庢彃鈻撻崼鏇熷€甸柣銏㈡暬閹稿懘宕熼姘鳖吅闂佸搫璇為崟顐熷亾瀹曞洨纾煎璺侯儐缁舵煡鏌ｉ埊娆忔噽缁犳棃鏌ㄩ弮鍥у姷闂備焦瀵х粙鎴︽儗娴ｇ儤宕查柟杈剧畱閻愬﹪鏌ｉ幇閭︽澓婵炲吋鍔欓弻銈夋偂鎼粹剝娈柣搴＄仛閻擄繝骞嗛崘顔肩婵絾鍔欓弻鈩冩媴鐟欏嫮鍑￠梺璇″枟濞叉粎鍒掗弮鍫熷殝闁?

    Args:
        func_or_name: 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囥€€閸嬫捇鎮介悽鍛婂瘶闁告洦鍨扮粻锝夋煛瀹擃喖鎳忛幉鑽ょ磽娴ｈ娈ｇ紓鍌涙皑閹蹭即宕卞☉妯啃曢悗骞垮劚濞?

    Returns:
        str: 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏂垮悑閸庡秹鏌涢弴鐐╁亾瀹曞洨纾煎璺鸿嫰椤ｅジ鏌涢妸锝呭闁逞屽墯缁嬫帗銇勯幋婊呭妽缂佸顦甸幊鐘荤叕濞村浜鹃柛鎰典簽閻?
    """
    if isinstance(func_or_name, str):
        return func_or_name
    
    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绺藉绯rch OpOverload闂佽娴烽弫鎼佹煢?
    if hasattr(func_or_name, "name"):
        # 闂備胶顭堢换鎰版偋閸℃稒鍎嶉柛鎾楀嫬鐝伴梺鍝勬川婵數鐥鐐寸厵闁诡厽甯掗崝銉︻殽閻愯尙绠荤€规洩缍佸璺侯潖閹闂佽绻掗崑鐔煎磻閻愬搫鐒?
        try:
            name = func_or_name.name
            # 婵犵鈧厖澹曢梻浣告惈鐞氼偊宕曢幓鎹綁骞栨担姝屝曢梺鎸庢婵倗鐟ч梺璇插缁嬫帗銇勯幋婊呭妽缂?
            if isinstance(name, str):
                return name
        except Exception:
            pass
    
    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绺藉绯rch OpOverload闂佽娴烽弫鎼佹煢閺嵮冾伃闁诡垰鍟村畷鐔虹礊濡も偓閳藉骞橀姘缂傚倷绀侀ˇ顖滅矓閻㈢钃熼柣?
    if hasattr(func_or_name, "__repr__"):
        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉㈡杹閸嬫挸鈽夊▎鎿冩晞濞达絽婀遍埢鏃堟煠閼规壆鍫柍褜鍓欓崯鎵垝閸儲鍋栭悗闈涙憸椤︻噣姊虹紒妯虹婵炲鐩獮鍐ㄎ旈崘鈺佹瀭闂佹寧绻傚Λ娑㈠焵椤戣法鐭欑€规洘鐟╅幖褰掑捶椤撶喐鐦撻梺璇插缁嬫帡宕濋弴銏犵畺闁哄洨濮烽惌?
        repr_str = repr(func_or_name)
        # 闂備礁鎼粔鍫曞储瑜忓Σ鎰版晸閻樺磭鍔靛┑顔矫悡鎴︽⒑閸濆嫬顏撮柛銊ф櫕濡?OpOverload(op='aten.lift_fresh', overload='default')>
        if "op='" in repr_str:
            op_part = repr_str.split("op='")[1].split("'").pop(0)
            return op_part
    
    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褍鐝樻繝闈涖€奱me__闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛娑卞枤閺嗙娀鏌ｆ惔锝嗘毄闂?
    if hasattr(func_or_name, "__name__"):
        return func_or_name.__name__
    
    # 濠电偠鎻徊鍓у垝閸垺瀚婚柣鏃傚帶鐎氬鏌嶈鐟欙箓骞栨潏鍓хɑ闁伙綁浜堕弻鐔兼濞戙埄鏁婄€光偓閸曨剚娅栭悗鍏夊亾闁告劦浜為澶愭⒑閹肩偛鍔ら柛瀣洴閹缚顦寸紒顕呭弮閺佸倿鎳楅鐐村仩婵炴垶鐗曟俊鍧楁煏?
    return str(func_or_name)


# 闂備浇銆€閸嬫挻銇勯弽銊р槈闁伙富鍣ｉ弻锝夊Ω閵夈儺浠肩紓浣稿船閻栧ジ寮诲畝鍐杸闁哄啫鍊甸崑鎾诲蓟閸涘瓨鍋愰柟缁樺笚閻︼綁姊烘潪鐗堫樂闁告鍟块埢鏃堟晝閸屾俺袝?- MindSpore闂佽楠稿﹢閬嶅磻閻旇偐宓?
# 闂佸搫顦弲婊堟偡閵堝洩濮虫繛宸簻閸欏﹥銇勯弽銊︾殤闁糕晜顨婇幃宄扳枎鎼淬倕鍘″┑鐐茬墛閸ㄧ敻鏌ｅΟ娆惧殭婵炲懌鍊濋弻娑㈠箳閹惧灈妲堢紓鍌氬€归幑鍥х暦濞嗘挻鍤嶉柕澶涢檮椤斿秹姊洪幐搴ｂ槈orch4ms濠电偞娼欓崥瀣枈瀹ュ洠鍋撳銉モ偓婵嬬嵁鐎ｎ噮鏁傞柛銉㈡櫇椤旀劖绻涚€涙鐭嬬紒瀣灴瀹曠敻鏌嗗鍛€梺鍝勵槼閸庤崵鈧碍鐟ラ湁闁挎繂鐗婄涵鍫曟煛娑旂晛dSpore闂佽楠稿﹢閬嶅磻閻旇偐宓?
TENSOR_CONSTRUCTORS = {
    "ones",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙缁€?闁诲酣娼ч埢鍫ユ煕?
    "zeros",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙缁€?闁诲酣娼ч埢鍫ユ煕?
    "empty",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙鐎氬銇勮箛鎾愁仼闁诲繈鍎遍埞鎴︽倵閸偄绲婚梺缁橆焾椤曆冣枍?
    "tensor",  # 濠电偛顕慨瀵糕偓娑掓櫊瀵娊鎮㈤悡搴ｎ唹濡炪倖姊婚崢褔鎮橀敍鍕ㄥ亾閻愮懓鈧洟骞栭銈嗩潟闁割偅娲橀悡?
    "arange",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎯у妞瑰啿顭跨捄鐚存敾闁崇粯娲熼弻鈩冩媴鐟欏嫮鍑￠梺鎼炲姂閹晝鎷犻崣澶樹画
    "eye",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙绾偓闂佸搫娲﹀銊х矓閹绢喗鐓熼柡鍛Т铻ｉ柍?
    "randn",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鐐▕閺佹劙宕辫箛鎾插婵炶揪绲块…鍫ユ倵婵犳碍鍋ㄩ柛鐔告綑閳绘捇濮€閵堝懎鐝橀梺鍛婄箓鐎氼噣鎮欐繝鍥ㄢ拺?
    "rand",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙闁裤倝鏌涢妷鎴濆暟濡差垶姊洪崨濠傜瑨婵☆偅顨堢划鈺呮倻閼恒儮鎸勯棅顐㈡处濮婂湱鑺卞鎵佸亾闂堟稈鏋呴梺?
    "randint",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙閺嬩線鎮楀☉娅虫垵鈻撻崼鏇熲拻闁告侗鍘剧粻鍙夌節瑜夐崑鎾绘倵闂堟稈鏋呴梺?
    "full",  # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎯ь嚟缁犳瑦銇勯幇鈺佺仼閻㈩垳濞€閺岀喓绮欓幐搴㈡倷闂佷紮缍佺粻鏍х暦閹扮増鍤冮柍鍝勫€婚弳鐘绘倵闂堟稈鏋呴梺?
    "as_tensor",  # 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳绘棃鏌涘┑鍡楊伀闁绘劕锕?
}

# TODO(wen): use existing types, either from torch or mindspore
SUPPORTED_MINDSRORE_PLATFORM = ["cpu", "gpu", "npu"]


class RuntimeProperty:
    """
    闂佸搫顦弲婊堝礉濮椻偓閵嗕線骞嬮敃鈧猾宥夋偣妤︽寧顏犳繛纭风秮閺岀喖宕担鍛婂€庨梻浣藉吹閸嬫稑螞濞戞碍鍋?

    缂傚倷鑳舵刊瀵告閺囥垹绠栧┑鈩冩▓rch4ms闂備焦鐪归崝宀€鈧凹鍨抽幑銏狀吋閸ャ劌浠掗柣蹇曞仧閸嬫捇姊绘担瑙勭凡缂佸鐖奸幃鍧楀幢濞戞瑦娅栭柣蹇曞仩濡嫰鎯侀崼鏇熺厵濠靛倸顦晶鍙夈亜閺冣偓濞叉ê顕ラ崟顖氱倞闁冲搫鍟版晥闂備礁鎼粔鍫曟煃瑜忕粣鏃€绻涢崼娑樼伈鐎殿喚鏁婚幃婊兾熺紒姗嗗晙闂備焦鐪归崹濠氬窗閹版澘鍨傛慨妯挎硾闂傤垶鏌曟繛鍨姕閻庢碍鐓￠弻銈嗙附婢跺鐩庢繝娈垮枓閺呮稖褰侀悗鐟板婢ф宕愰妶鍥╃＜闁稿骸纾埀顒冾潐婵炲﹤顕ｉ锔藉亱闁割偅绻勯妶锔剧磽娓氣偓閹顦版惔锝夆攺婵犮垼娉涢悧鍐磻?

    Attributes:
        mesh: 闂佽崵濮抽悞锕傚磿閹跺壙鍥╂閺冨牆绠ｉ柣鎰版涧椤ユ洟姊绘担瑙勭凡缂佸鐖奸幃鍧楀幢濞戞瑦娅栭悗鍏夊亾闁逞屽墴瀵偊濡堕崱娆樻锤闁硅偐璇濋妶鍛讲闂佽崵鍋炵粙鎴︽儗娓氣偓椤㈡﹢宕妷褌绗?
        prng: PRNG闂傚倸鍊搁幊搴ｆ崲閹存績鏀﹂柍褜鍓熼弻鈩冩媴閻熼偊妫嗛梺杞扮劍閹瑰洭鐛€ｎ喖绠涢柣婵勫€濋幃妤呮濞戞瑯妫﹂梺?
        autocast_dtype: 闂備胶鍘ч〃搴㈢濠婂嫭鍙忛柍杞拌剨鎼达紕鏆嬮柣妤€鐗嗛埀顑惧€楃槐鎺楀磿瀹曞洠鍋撶涵鍛彧闁瑰嘲鎳愰幑鍕Ω閿旇姤顓归梻浣圭湽閸斿瞼鈧凹鍙冨鎶芥偄閻撳海顔夊銈嗘⒐瀹曟﹢姊?
    """
    mesh: Any
    prng: Any
    autocast_dtype: Any

    def __init__(self, mesh, prng, autocast_dtype):
        """
        闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛瀹ュ浂鍚嬮梺鑽ゅ仦缁嬫垿寮甸鈧—鍐磼濠娾偓濞岊亪鏌ｉ幇顔克夐柛?

        Args:
            mesh: 闂佽崵濮抽悞锕傚磿閹跺壙鍥╂閺冨牆绠ｉ柣鎰版涧椤ユ洟姊绘担瑙勭凡缂佸鐖奸幃?
            prng: 闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟顒傛寗NG闂佽閰ｅ褍螞濠靛绠?
            autocast_dtype: 闂備胶鍘ч〃搴㈢濠婂嫭鍙忛柍杞拌剨鎼达紕鏆嬮柣妤€鐗嗛埀顑惧€楃槐鎺楀磿瀹曞洠鍋撶憴鍕枙鐎殿噮鍋婇幃褔宕煎┑鍫涘亰缂傚倷绶氶幃?
        """
        self.mesh = mesh
        self.prng = prng
        self.autocast_dtype = autocast_dtype

    def override(self, **kwargs):
        """
        闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鐐构濞岊亪鏌ｉ幇顔克夐柛瀣崄椤﹁埖銇勯埡鍌氬壆闂佸搫璇炵仦鑺ヮ啅闂?

        闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎯ь嚟閳绘棃鏌嶈閳绘梹銇勮箛鎾村櫤闁绘挴鍋撻梻浣圭湽閸斿矂宕甸悥鎶弐rideProperty闂佽娴烽弫鎼佹煢閺嵮冾伃闁轰礁绉撮悾婵嬪焵椤掑嫬鏋侀柕鍫濇椤╂煡骞栫€涙绠撻梻浣告惈閸燁垶宕曟總鎼炩偓鍛村箚閸曨垰鍐€鐟滃繒绮旀總鍛婄厱闁规儳纾瓭闂佹椿鍋呴敃銏ょ嵁閳ь剛鎲哥€ｎ喖鐒?

        Args:
            **kwargs: 闂佽崵鍠愬ú鎴澝归崶顑锯偓鍛村箚閸曨垰鍐€闁伙綁浜堕幃姗€鎮欓棃娑楁勃闂侀€炲啫鏆欓柟鎼炲€濋弻娑滅疀濮橆剛鍘梺鍝勮嫰閿曨亜鐣?

        Returns:
            OverrideProperty: 闂佽崵鍠愬ú鏍涘☉妯忕儤绻濋崟顏呭媰闂佺粯鍔楃悰銉╁磻閹捐妲诲銈嗘礃鐎?
        """
        return OverrideProperty(self, kwargs)

    def get_and_rotate_prng_key(self):
        """
        闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墰瀹撲線鏌ょ粙璺ㄤ粵闂佸搫顦遍崑鐔煎箖閺勫硟G闂佽閰ｅ褍螞濠靛绠?

        闂佸搫顦弲婊堟偡閿曗偓鍗遍柛婵勫劜閸忔粍銇勯弮鍥у惞缂佺姳绮欏濠氬川椤撶姷顔夊┑鐘欌偓閸嬫捇姊洪悷鎵虎缂佸纾槐鐐哄籍閳ь剛绮欐径鎰劦闁硅櫕绋撻埀顒佺⊕鑿ら柛瀣崄椤﹀瓨绻涢崼鐔风仼闁逞屽墮濠€閬嶅磻閻旇偐宓侀柛銉墮濡﹢鏌ｉ悢绋款棆缁绢厸鍋撻梻浣瑰缁嬫垿寮甸鍕剨闁炽儲鏋奸弸搴ㄦ⒔閸ヮ剚鍎嶉柣鏂垮悑閸嬨劑鏌曟繝蹇撶槣闁告柨鍟撮弻锟犲磼濠靛牊鍏滈柛顐ｆ礃閻掗箖鏌熺€涙ê绗х紒鎰殔闇夋繝褏濮撮幊蹇涘疾缁嬪簱妲堥柟缁㈠灠娴滅偓绻涢幋鐐存儎濞存粍绻堝缁樼節閸ャ劌鍓梺鍛婃礋閺岋繝宕煎┑鍥ㄥ創闂佷紮闄勯崹鍧楀蓟閿曞倸唯缂佲偓婢跺娈介柣鎰硾閻撴劖绻涢幓鎺撳仴鐎殿噮鍓熷鍫曞垂椤旇姤娈介梻鍌欑婵″灝鈹戦鑺ュ€愭鐐╁亾婵炶揪绲块。浠嬪磻?

        Returns:
            闂備浇顕ф俊铏圭磼閵婏腹鎸勯棅顐㈡处濮婂湱鑺卞鑸电厵闁割煈鍠氬皬缂傚倸绉靛Λ鍐箚閸愵喖绀嬮柣鎾亾PRNG闂佽閰ｅ褍螞濠靛绠?
        """
        old_key = self.prng
        # 缂傚倷鑳舵慨顓㈠磻閹剧粯鐓曟俊銈勭劍缁€瀣煃瑜嶇粭鎺撱亜閵堝懎鏆為柟宄版噹椤劑鍩€椤掑倹瀚婚柣鏃傚帶濡﹢鏌熼崹顐ょ▓闂佽瀛╃粙鎺楀礉瑜忓Σ鎰攽閸喎鍘瑰銈嗘瀹曠數绮绘禒瀣拻闁告侗鍘剧粻鍙夌節瑜夐崑鎾绘⒑?
        self.prng = (old_key + 1) % (1 << 31)
        return old_key


class OverrideProperty(RuntimeProperty):
    """
    闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛鈾€鏅滈懜褰掓⒑閻戔晜娅嗛柣妤佺矌閹?

    闂備胶顭堢换瀣归崶顒夋晩闊洦姊婚埢鏃堟倵濞戞鎴︽煟閻斿憡绀€婵☆偅绋戠叅濠电姴鍟禍銈夋煙閻楀牊鏉搁梻浣告惈閸熷啿鈻斿☉銏″創婵せ鍋撴鐐╁亾閻熸粌绻愰埢鎾诲箣閻橀潧鏆楁繛鏉戝悑閻熝呯矆婢跺本鍠愰柣妤€鐗婂畷鍕亜閺囧憞鍥х＜婵椴搁崜鎴︽⒑閻熸澘顏梻浣瑰缁嬫垿鎯岄崒鐐偓鍛節濮橆剛顦ч梺鍓插亞閸ｃ儱顫忔ィ鍐╃厸閻忕偠顕ч崝銉︺亜閳哄倸鍓梺鍝勮癁閸涱喗鍠曢梻浣侯焾缁绘ê顭囬懡銈嗩潟?
    濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞鐎ｎ兘鏋栭悗骞垮劚閹虫劙骞楅悩缁樼厱闁挎柨鎼俊濂告煕閵娿儳鍊為梺缁樺姌閵嗏偓闁稿鎹囬崺鈧€规洘宀搁獮宥夋偂閹达附鍊堕柣鎰版涧娴狅箓鏌嶈閸犳岸宕甸悩缁樺仯闁诲繒鍎ゆ竟瀣磻?

    Args:
        parent: 闂備胶绮悧婊嗙亞untimeProperty闂佽娴烽弫鎼佹煢?
        override: 闂佽崵鍠愬ú鎴澝归崶顑锯偓鍛村箚閸曨垰鍐€闁伙綁浜堕幃姗€鎮欓棃娑楁勃闂侀€炲啫鏆熼柟鐣屽枛閺?
    """

    def __init__(self, parent, override):
        """
        闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛瀹ュ棜鍩為梻浣哄劦閺呮粓鎮ч弴銏″創婵せ鍋撴鐐╁亾?

        Args:
            parent: 闂備胶绮悧鐐测枖濞戙垺鍎撴慨妞诲亾妤犵偐鍋撻悷婊冪Ч椤㈡岸骞?
            override: 闂佽崵鍠愬ú鏍涘☉妯忕儤绻濋崟顏呭媰闂佺粯鍔楃悰銉╁磻閹捐妲婚梺鐑╁閸パ咁槯?
        """
        self.parent = parent
        self._override = dict(override)

    def __getattr__(self, name):
        """
        闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉㈡櫃濞岊亪鏌ｉ幇顔克夐柛瀣崄椤у倻绱掓潏銊х畺閻庣數鍘ц灒闁告繂瀚妤佺箾鏉堝墽绉繛澶嬫礋瀵偊濡堕崶銊ユ毇闂佺硶鍓濋悷锔惧娴煎瓨鐓?

        闁荤喐绮庢晶妤呭箲娓氣偓椤㈡碍鏅ラ梺绋挎湰濮樸劌顭囬敐澶嬬厵闁告洦鍓熼弻銊モ槈濡偐鍔銈傛櫅椤嘲鐣峰Δ鍛唶闁绘洑鐒﹂埛鏇㈡⒑閸濆嫯顫﹂柛搴㈠絻鍗遍柟闂寸鐟欙箓鏌ㄩ弮鍥撶紒鐘冲浮閹兘寮撮悙鎼￥濠电偞褰冮敃顏勭暦閹邦喗鍏滃瀣捣椤︻喗绻濈喊妯峰亾閸愭祴鍋撹ぐ鎺撳€跺鑸靛姇鐎氬顭跨捄鐚村伐闁诲繒鍠栧鍫曞煛閸屾稓鍙嗗┑鐐插级閻楁粓骞夋导鏉戝耿婵炲棙鍔楅敍鎰版⒑缁嬪尅鍔熼柕鍡楊儑濡?
        闂備礁鎲￠悢顒傜不閹达箑鍨傜紒鍌涘笚閹棃鏁愰崨顖氬箑闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛鎰劤濞堟悂鏌ｉ悩闈涗汗闁逞屽墲鐏忣亪宕㈤鍕厾闁诡垎鍐┬╅悷婊勬緲濞差厽淇?

        Args:
            name: 闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛鎰ㄦ櫅閳ь剙纾槐?

        Returns:
            闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛鎰剁到娴?
        """
        if name in self._override:
            return self._override[name]
        return getattr(self.parent, name)


class Environment(contextlib.ContextDecorator):
    """
   torch4ms闂備焦鐪归崝宀€鈧凹鍙冮幃褏鈧湱濮烽悿鈧梺鍛婂姉閻ｇ偓绻濋埛鈧崘銊︽闁荤偞纰嶉弲顒傗偓鍏夊亾闁逞屽墴椤㈡﹢骞栨担鐟颁哗闂佸憡绻冨缍痮rch闂備礁鎲＄敮鐐差瀶缁侯様dSpore闂備焦鐪归崝宀€鈧凹鍨伴湁闁糕剝绋戠粻鏌ユ煏韫囥儳鎮肩紒鐘崇墱缁?

   闂佽崵濮村ú銏ゅ磿瀹曞洦鍋栭柟宄版噹椤劑鍩€椤掑倹瀚婚柣鏂挎憸閳绘柨鈹戦悩杈厡闁荤喐鎹囬弻锟犲磼濮橆厼绐涘銈嗘尰閹倿骞冮崼鏇炲耿婵°倓鑳惰ぐ婊堟⒑閹稿海鈽夐柣顓濊兌缁牏鈧綆鍓氱€氬鏌ㄥ┑鍡欑缂?
   - 缂傚倸鍊风粈渚€鎮洪妸锔藉弿闁靛繈鍨绘稉宥嗕繆閵堝倸浜鹃梺鐑╁墲閻熴儵鍩㈤弮鍫澪╅柕澶堝劜閺夋悂鏌ｉ悙瀵糕棨闁告柨鐭傞獮蹇斿閺夋垹顦梺绯曞墲椤曟挳骞掑Δ鈧粈鍕煠閹帒鍔滄繛?
   - 缂傚倷鑳舵刊瀵告閺囥垹绠栧┑鐘叉处閳锋洟鐓崶銊︹拹缂併劍宀搁弻鈩冩媴閻熼偊妫嗛梺杞扮劍閹瑰洭鐛?
   - 闂傚倷鐒﹀妯肩矓閸洘鍋柛鈩兦滄禍婊堟煕閿曗偓閹線姊?
   - 闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墕缁€鍡涙煕閳╁喚娈旂紒鍙夋そ閺屾稑顭ㄩ崘鈺傛嫳婵犫拃鍛珪闁?
   - 闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸
    """

    def __init__(self, configuration=None):
        """
        闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛閸繄鐛晇ironment闂佽楠稿﹢閬嶅磻濡吋顐?

        Args:
            configuration: 闂備礁鎲￠悷顖炲垂閸洖鐒靛┑鐐茬墛閸ㄥ潡寮绘繝鍌ゅ悑闁搞儮鏅滈悗顓㈡煟鎼达絾鏆╅梺鑺ョ墪鐎氫即寮鍛殕闁告洦鍘肩粭锟犳煟閻橀亶妾烽柛濠冩尰缁绘盯宕堕浣镐缓闂侀潧艌閺呮繄鏁☉銏″仯濞达綁娼ч埀顒佺箞瀹曘垽濡堕崶鈺冿紴?
        """
        # 闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛閸噥鍔塶dSpore濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崟顓炴殫?
        self._function_mode = XLAFunctionMode(self)
        self._dispatch_mode = XLADispatchMode(self)

        # 缂傚倷鑳舵慨鐢告煟閳╁啰鎳冮柍缁樻婵℃悂濡烽妷锔芥緫闂佽崵鍋炴笟妤呮偂婢跺本顫曢柟娈垮枓閸嬫挸鈽夊▍顓т邯瀹曟垵鐣￠崬婕坥rch闂備礁鎲＄敮鐐差瀶缁侯様dSpore闂備焦鐪归崝宀€鈧凹鍘煎嵄鐟滃繑绂?
        self._ops = {}
        # 闂備礁鎲＄敮鎺懳涘鍡╂毎闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚劋閸嬫ɑ銇勯鐔风缂佹劖顨婇幃妤€鈽夊▍顓т邯瀹曟垵顓奸崱妤冪獮閻庡箍鍎卞Λ娆戝緤娴犲鐓欓柛顭戝枤灏忕紓鍌氱У濡啴骞嗛崘顔肩闁诲骸顭烽幃宄扳枎濞嗘垵鍩岄梺姹囧€曠€氫即骞?
        self._decomps = {}

        # 闂備礁鎲″缁樻叏閹灐褰掑炊瑜夐弸鏍煏婵炲灝鍔氶柡鍌楀亾闂備焦鐪归崝宀€鈧凹鍣ｉ幃楣冩嚒閵堝倸浜?
        self.load_ops()

        # 闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛瀹ュ泦褔姊洪崫鍕ら柕鍡楊儑濡叉劕鈻庨幘宕囶槴闂佺硶鍓濋〃鍫ユ倵閻㈢數顔戝銈嗘尭閹芥粎鍒掔拠鍙傛棃宕橀埡鍌涱吂闂?
        _mesh = None
        # 闂備礁鎲″缁樻叏閹灐褰掑炊椤掍胶鍘愰悗骞垮劚濞层劑寮?
        self.config = configuration or config.Configuration()

        # 闂備礁鎼粔椋庘偓瑙勬尫缁舵岸寮绘繝鍌ゅ悑闁搞儮鏅滈悗顓㈡煟閻樿京顦﹀褌绮欓幃鍧楀传閸楁捕dSpore闂佸搫顦弲婊堝礉濮椻偓閵嗕線骞嬪顏嗗枛閸ㄦ儳鐣烽崶鈺婃敤
        try:
            from mindspore import context
            
            # 闂佽娴烽幊鎾绘煕濞嗗繒绠婚柟鐐藉灩閻ｏ繝寮剁捄銊﹀仹闂傚倷鐒﹀妯肩矓閸洘鍋柛鈩冪懁濞岊亪鏌ｉ幇顔克夐柛瀣崄椤у倻绱掓潏銊х畼婵炴垹鏁婚、娆撴嚒閵堝浂鍟嶉梻浣告啞椤ㄥ懘宕㈤弽銊х闁搞儮鏅欏▽顏堟煟閹邦喛藟闁稿鎹侀ˇ杈╃磼濡も偓椤﹂亶鍩€椤掍胶鈯曢柨姘節閳ь剛绮欐繝鍥ㄥ亜闁告挷鑳堕幉瑙勭箾閺夋垵鎮戦柤褰掔畺瀹曠敻寮?
            use_graph_mode = getattr(self.config, 'use_ms_graph_mode', False)
            device_target = getattr(self.config, 'default_device_target', 'CPU')
            
            # 闂備胶鎳撻悘姘跺箰缁嬭法鏆ら柛鎰典簼鐎氼剟鏌涢幇顓夛附绻涢敐鍛闁告挻绻冪€?
            logger.debug(f"Environment initialization: use_graph_mode={use_graph_mode}, device_target={device_target}")
            
            # 闂佽崵濮崇粈浣规櫠娴犲鍋柛鈩兩戞禍銈夋煙閻楀牊鏉告繝纰樻閸嬫挸鐣烽崶鈺婃敤
            mode = context.GRAPH_MODE if use_graph_mode else context.PYNATIVE_MODE
            context.set_context(mode=mode)
            
            # 闂佽崵濮崇粈浣规櫠娴犲鍋柛鈩冪懄婵ジ鏌熼鍡楁湰鏍￠梻浣哄劦閺呪晠宕板Δ鍛亯?
            try:
                context.set_context(device_target=device_target)
                logger.debug("Successfully set MindSpore device target")
            except Exception as e:
                logger.warning(f"Failed to set device target to {device_target}, using CPU fallback: {e}")
                context.set_context(device_target='CPU')
        except ImportError:
            logger.warning("MindSpore not available, running in fallback mode")
        except Exception as e:
            logger.warning(f"Failed to configure MindSpore context: {e}")

        # 闂備胶绮划鐘诲垂娴兼番鈧倿濡搁埡浣叫曞銈嗙墬缁秹寮宠箛娑欑厽婵☆垰鐏濋悡鎰版煃?
        self.enabled = False

        # 闂備胶鍘ч〃搴㈢濠婂嫭鍙忛柍杞拌剨鎼达紕鏆嬮柣妤€鐗嗛埀顑惧€楃槐鎺楀磿瀹曞洠鍋撻悷鎵紞闁绘艾澧介幏鐘绘嚑椤戣棄浜?
        autocast_dtype = None

        # 闂備礁鎲＄敮妤冩崲閸岀儑缍栭柟鐗堟緲缁€宀勬煛瀹ュ鐓涢柛顐犲灩閸斿鏌￠崱娆忔灁缂侇喗鏌ㄩ濂稿川椤栨稒鍟㈤梻浣瑰缁嬫垶绺介弮鈧换娑㈠炊椤掍礁浠洪梺鎰佸枟婵orch闂備焦鐪归崝宀€鈧凹鍓熷畷褰掑垂椤愶絽寮块柣搴稻缂嶆帡鏌?
        _ms_seed = torch.initial_seed() % (1 << 31)
        # 濠电偠鎻紞鈧繛澶嬫礋瀵偊濡堕崶鈺傦紡闁荤姵浜介崝澶愬蓟閵堝鐓涢柛顐亜婢ь喗绻濋埀顒傗偓鐢电《閸嬫挸鈽夊▍顓т邯瀹曟垵顓奸崱娆屾敵濠电娀娼уΛ娑㈠箺閻樿绾ч柍鍝勫€告慨灞俱亜閵忊€崇伌鐎殿噮鍠氶幑鍕惞鐟欏嫬澧ら梻?
        self._property = threading.local()
        self._property.content = [
            RuntimeProperty(
                mesh=_mesh, prng=_ms_seed, autocast_dtype=autocast_dtype)
        ]

    @property
    def param(self):
        return self._property.content[-1]

    def manual_seed(self, key):
        if isinstance(key, torch.Tensor):
            assert key.ndim == 0, 'manual seed can only take scalars'
            assert not key.dtype.is_floating_point, 'manual seed can only be integers'

            if isinstance(key, Tensor):
                key = key._elem
            else:
                key = key.item()

        # 闂佽崵濮崇粈浣规櫠娴犲鍋柛婵嗗川ndSpore闂傚倸鍊搁幊搴ｆ崲閹存績鏀﹂柍褜鍓涚槐鎺撳緞婵犲嫅銏ゆ煟?
        try:
            import mindspore as ms
            ms.set_seed(key)
        except ImportError:
            logger.warning("MindSpore not available, cannot set seed")

        # 闂備礁鎼ú銈夋偤閵娾晛钃熷┑鐘插暞娴溿倝鏌熼悧鍫熸澑闂備礁鎼崯鍐测枖濞戙垺鍎撴慨妞诲亾妤犵偐鍋?
        new_prop = self.param.override(prng=key)
        self._property.content.append(new_prop)

    @property
    def prng_key(self):
        return self.param.prng

    def _should_use_torch4ms_tensor(self, device):
        """
        闂備礁鎲＄敮鍥磹閺嶎厼钃熼柛銉墮閸欏﹥銇勯弽銊ь暡闁稿骸锕獮鏍偓娑櫳戦ˉ鍡樸亜閺囩喓顣查柟宄版噽閹瑰嫰濡搁敂鑺ヮ吂torch4ms闁诲酣娼ч埢鍫ユ煕?

        Args:
            device: 闂佽崵濮抽悞锕傚磿閹跺壙鍥х暦閵夈儺鍚嬮柛銉ユ閸嬨倝鐛€ｎ喖鍐€闁哥喎楠搁…璺ㄦ崉閻戞ɑ鎮欏銈嗘礃鐎?

        Returns:
            bool: 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞鐎ｎ偄鍔呴梺鍝勫暙濞村倿宕垫径濞掑綊鏁愰崼鐔恒€婇梺杞扮嫍rch4ms闁诲酣娼ч埢鍫ユ煕閿濆棙銇濈€规洘鑹鹃埢搴ㄥ箳閺冨偆鍞归梻浣规偠閸庢煡鎳撻崓绠別
        """
        if device is None:
            # 濠电偠鎻紞鈧繛澶嬫礋瀵偊濡舵径瀣帎閻庡箍鍎卞ú銊╁几閸屾埃妲堥柟鍨暙楠炴ɑ绻涢崼鐔风仸濠碘槅鍨遍娆撳触閸ヮ剚鍋ｅù锝囨嚀閸斻倖銇?
            if hasattr(torch, "get_default_device"):
                device = torch.get_default_device()
            else:
                # torch 2.1 濠电偞鍨堕幐鍝ョ矓娴ｅ啨浜瑰ù锝呮贡閻?get_default_device闂備焦瀵х粙鎴﹀嫉椤掑倵鍋撻崹顐ょ煁濠碘槅鍨遍娆撳触?CPU 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶顬?
                device = "cpu"

        # 闂備礁鎼粔鏉懨洪妶澶婇棷鐎规洜濞€瀵粙宕惔鈽嗙唵閻犺櫣鍎ら幖鎰版煙椤旇姤绀堢紒?
        if isinstance(device, torch.device):
            device = device.type

        if ':' in device:
            device = device.split(':')[0]

        if device == 'cpu':
            return False
        if device == 'cuda':
            return self.config.treat_cuda_as_mindspore_device
        if device == 'mindspore':
            return True
        if device == 'privateuseone':
            return True
        if device == 'meta':
            return self.enabled
        return False

    def load_ops(self):
        """
        闂備礁鎲″缁樻叏閹灐褰掑炊椤掆偓缁犮儵鏌嶈鐎氬顭跨捄渚剱闁哄棗鐗撻弻娑㈠箛椤掑倻浼囧┑鐐茬墛閸ㄥ湱鍒掔拠鍙傛棃鍩€椤掑嫭鍋ゆ繛鍡樺姈婵粍銇勯幒宥囶槮閹兼潙锕弻娑㈠箣閿濆憛鎾绘煛閸℃瑥鏋涚€规洦浜炴禒锕傛寠婢跺备鍋撴繝姘仭婵炲棙鐟ч崚浼存煕閵堝鎲剧€?

        濠电偛顕慨瀛橆殽閹间礁绠栭柛銉ｅ妿閳绘梹銇勮箛鎾村剦濞撴埃鍋撶€规洜顭堣灃闁逞屽墴椤㈡岸鏌嗗鍛槯闂侀潧顦崕瀵糕偓姘懄缁绘稒寰勯崼婵嗩瀳闂佸摜鍋樼划娆撶嵁濞嗗浚鍚嬮柛鏇ㄥ幘閳绘洟姊洪崨濠傜婵″墽琚眓dSpore闂備焦鐪归崝宀€鈧凹鍘煎嵄鐟滃繑绂嶉幖浣哥闁告挷鑳堕ˇ顕€姊洪崨濠勫ⅹ闁瑰啿绻掗埀顒佺閺?
        - 闂備礁鎼粔鍓佺磼濞差亞鐣烘鐐寸懃椤撳ジ宕熼鐘灆
        - 闂備浇妗ㄩ悞锕€顭垮鈧、妤呮偄閸涘﹣姘﹂梺鍦濮?
        - 闂備礁鎲＄敮鎺懳涘鍡╂毎闂備礁鎲￠崹鍏兼叏閵堝姹?
        """
        # 闂佽娴烽弫鎼佸储瑜斿畷锝夊幢濞嗘垳绗夊┑掳鍊愰崑鎾绘煟閳╁啰鎳呴柍褜鍓欏﹢閬嶅磻閻旇偐宓侀柛銉仜閻旂厧鐏抽柧蹇ｅ亜娴?
        # 婵犵數鍋涢ˇ顓㈠礉瀹ュ绀堝ù鐓庣摠閺咁剚鎱ㄥΟ铏癸紞缂佺姴缍婂娲箵閹烘梻鍔┑鐐存尭婢у酣骞夐悧鍫熷閻熸瑥瀚々閬嶆⒑绾拋鍤冩繝鈶╁亾闁荤姵鍔楅崗淇皀dSpore闂備胶鍎甸弲婵嬫煕濞呰娲﹂崕宥夋煕閺囩喎鍔屽┑鐐舵彧缁插墽鍒掑畝鍕仾闁告洦鍨遍崑?
        from torch4ms.ops import maten, mtorch

        # 闂備礁鎲″缁樻叏閹灐褰掑炊椤帞鐭楅梺鍛婃礃濞堟﹢姊洪崨濠傚闁活剛鍘ч埢鎾诲箣閻樺吀绗夊┑掳鍊愰崑鎾绘煟?
        # 闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤︻噣姊洪崫鍕ラ悗?is_mindspore_function 闂備礁鎼粔鏉懨洪妶鍥ㄥ床闁哄啫鐗嗙粈鍡涙煕閳╁喚娈旈柣鎺戙偢閹鈽夊▍顓т邯瀹?
        for k, v in itertools.chain(ops_registry.all_aten_ops.items(),
                                    ops_registry.all_torch_functions.items()):
            if v.is_mindspore_function:
                # 闂佽瀛╃粙鎺楁晪闂佺顑呯涵鐎抧dSpore闂備胶鍎甸弲娑㈡偤閵娧勬殰閻庣數纭堕崑鎾诲捶椤撶偘鎴峰Δ鐘靛仜濞差參骞嗛崘顔肩闁诡垱鐟ラ湁闁挎繂妫涢悳鑽ょ磼鏉堛劎鎳勯柟宄版噽閹瑰嫰濡搁敂鑺ヮ吂闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囥€€閸嬫捇鎮介悽鍛婂瘶闁告洦鍓氭刊瀛樼節婵炴儳浜鹃柣鐘冲姉閸犳牠寮婚妸鈺婃晪闁糕剝鐟чˇ?
                self._ops[k] = v
                # 闂備胶顭堢换鎺楀储瑜旈、娆撳箛椤撶姭鏋栭悗骞垮劚閹冲繘宕愰柆宥嗙厱婵炲棙锚閻忋儵鏌ｉ妸褍鏋涢柟顔荤矙婵℃悂濡烽鍏碱啅闂佽崵濮烽崑鎰板焵椤掆偓绾绢參寮堕挊澶堚偓鎺戭潩椤掑倹顫曟繛鍡樻尭鐟欙箓鎮橀悙璺盒撻柛濠傚暱閳藉骞樺畷鍥嗐垽鏌熼鑺ュ暗闁逞屽墰閺佹悂鏌﹂弽褍顏柡浣哥У瀵板嫭绻濇惔鈩冾啌闂備胶鍘ч崲鍙夌箾閸喎鐏寸€殿喖顭锋俊鐑芥晝閳ь剚绻濋姀鈥冲姸缂侇喖澧介幉?
                op_name = _name_of_func(k) if not isinstance(k, str) else k
                if isinstance(op_name, str) and op_name not in self._ops:
                    self._ops[op_name] = v
            else:
                # 闂佽瀛╃粙鎺楁晪闂佺顑呯粔鐟拔涙笟鈧崺鈧柟鑼閹峰懐绮欑捄銊㈠亾婵犳碍鍋℃繛鍡樼懅閹吋绻涢崼鐔风伌妤犵偞鐟ラ濂稿礋椤撶姭鏋?
                self._decomps[k] = v
                op_name = _name_of_func(k) if not isinstance(k, str) else k
                if isinstance(op_name, str) and op_name not in self._decomps:
                    self._decomps[op_name] = v
        
        # 闂備礁鎲″缁樻叏閹灐褰掑炊椤掆偓缁€鍡涙煕閳╁喚鍤ч柟鐑橆殔缁€鍕煠閹帒鍔滄繛?
        try:
            from torch4ms.decompositions import DECOMPOSITIONS, MUTABLE_DECOMPOSITION

            for k, v in DECOMPOSITIONS.items():
                op_name = _name_of_func(k) if not isinstance(k, str) else k
                if op_name not in self._decomps:
                    self._decomps[op_name] = ops_registry.Operator(
                        op_name,
                        v,
                        is_mindspore_function=False,
                        is_user_defined=False,
                        needs_env=False,
                        is_view_op=k in MUTABLE_DECOMPOSITION if not isinstance(k, str) else False,
                    )
        except Exception as e:
            logger.warning(
                "Failed to import decompositions module (%s). Some operations may not be available.",
                e,
            )

    def _get_op_or_decomp(self, func):
        """
        闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墮缁犺偐鈧箍鍎辩€氼喚绮欐繝鍥ㄥ€甸柣銏犵仛閸も偓缂備降鍔嶉悡锟犲箚閸愵喖绀勯柣姘兼垢dSpore闂佽楠稿﹢閬嶅磻閻旇偐宓侀柛銉墮缁狅綁鏌″畵顔煎暟閳ь剙顭烽幃宄扳枎濞嗘垵鍩岄梺鎼炲€濇禍璺侯嚕?
        
        闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤︻喗绻濋姀锝嗙【閻庢凹鍣ｉ獮鍐╃節閸愵亖鏋栭悗骞垮劚閹冲繘宕愭潏鈺冪＜闂佽娴烽崗姗€骞嗛崘顔肩闁诡垱鐟ラ湁闁挎繂妫涢惌灞俱亜?
        
        Args:
            func: PyTorch闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃傚帶缁狅綁鏌″鍐ㄥ闁诡垱鐟ラ湁闁挎繂妫涢惌灞俱亜?
            
        Returns:
            闂佽娴烽弫鎼佸箠閹炬儼濮抽柡灞诲劜閸庡秹鏌涢幋鐘虫珖erator闂佽娴烽弫鎼佹煢?
            
        Raises:
            OperatorNotFound: 闁荤喐绮庢晶妤呭箰缂佹鐝舵俊顖濆吹閳绘梻鈧箍鍎遍幊搴ㄦ偂閸岀偞鍊甸柣銏犵仛閸も偓缂備降鍔忕亸娆撳焵椤掆偓濠€閬嶅磻閻旇偐宓侀柛銉墮缁?
        """
        def _get_from_dict(op_dict, op):
            # cleaned malformed docstring
            op = op_dict.get(func)
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绺藉〒顪玶loadPacket缂傚倷绶氶幃?
            if op is None and isinstance(func, torch._ops.OpOverloadPacket):
                op = op_dict.get(func.default)
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绺藉〒姹穠erload缂傚倷绶氶幃?
            if op is None and isinstance(func, torch._ops.OpOverload):
                op = op_dict.get(func.overloadpacket)
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褏浼嬪┑鐘诧工閸燁垶宕愰柆宥嗙厱婵﹩鍓涘皬缂備焦顨呴ˇ闈涚暦閵壯傛勃缂佹稑顑呭▓鎼佹煟閻橀潧浜规俊鐙欏洤鐒电紒璇插閳绘捇骞嬮敃鈧粈鍕煠閹帒鍔滄繛鍫ｅ煐缁绘稒寰勯崼婵嗩瀳闂佸摜鍋樼划娆忕暦閻戣姤鍊绘俊顖濆吹瑜版煡姊洪幐搴ｂ槈闁绘鎳愬▎銏ゅΨ閿旇法绠氶梺绋挎湰閼归箖寮崜浣虹＝闁告劖鍎抽弸鐔兼煛瀹€鈧崰搴ㄥ煝閺冨牆鍗抽柣鎴濇濞堟悂鏌ｉ悩闈涗汗闁逞屽墲鐏忔瑩鎮烽姀銈嗙厱闁哄诞鍕畬濡炪們鍎遍敃顏勭暦濞嗘挻鍤嶉柕澶涢檮椤斿秹鏌ｆ惔锝嗘毄闂佽姤鐗曠€氫即寮?
            if op is None:
                op_name = _name_of_func(func)
                if isinstance(op_name, str):
                    op = op_dict.get(op_name)
            return op

        # 濠碘槅鍋撶徊楣冩偋閺囥垹鍌ㄦ繛鎴炵煯閻掑﹥绻濋棃娑冲姛婵¤尙顭堥湁闁绘ê寮堕幑锝嗙箾閹绘帗鍋ユ鐐村浮婵＄兘濡疯濠㈡牠姊虹紒妯肩煁濠㈢懓妫楅埢鎾诲箣閿曗偓缁犺偐鈧箍鍎辩€氼喚绮欐繝鍌楁闁瑰灝鍟獮妤呮煟閹垮嫮绡€妤?
        op = _get_from_dict(self._ops, func)

        if op is None:
            # 闂備礁缍婂褑銇愰悙鐢电當濠㈣埖鍔曠粈鍡涙煙閻㈤潧鍤遍梻浣筋潐娴滀粙宕曢柆宥嗗仾闁告洦鍨遍崑婵嬫煟濡も偓閻楀﹪姊洪幐搴ｂ槈闁兼椿鍨堕幆鍐礈瑜庣€氭岸鏌￠崶鈺佹灁闁告瑢鍋撻梻浣烘嚀閻忔岸宕曢幎钘夊瀭閹艰揪绲鹃崰鍡涙煥濠靛棙鍣规慨锝嗗姍閺?
            op = _get_from_dict(self._decomps, func)

        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞鐎ｎ剦娴勯悗骞垮劚濞层倖鎱ㄨ閺岀喖妫冨☉妯肩◤缂備焦顨呴ˇ闈涚暦濮樿鲸鏆滅紒鈧径鎰厵闁煎摜鏁搁埥澶愭煕閵堝纾兼慨妯哄船閻?
        if op is None:
            raise OperatorNotFound(
                f"Operator with name {_name_of_func(func)} has no lowering")

        return op

    def _is_same_device(self, the_tensor, new_device):
        """
        婵犵鈧厖澹曢梻浣告惈鐞氼偊宕曟潏鈺傤潟闁割偅娲橀悡鍌炵叓閸ャ劍鈷愮粭鎴︽⒑閸涘﹦鍟茬紓鍌涙皑缁厼鐣濋崟顒€鍓銈嗘⒒閺咁偊宕规總鍛婂仯濞达絿鎳撻崝銈嗐亜閿曗偓缁€鍌炴煟閹惧啿鐦ㄩ柛?

        Args:
            the_tensor: 闂佽崵鍠愬ú鎴︽倿閿曞伖澶愬川閺夋垼鎽曢梺闈涳紡閸曨厽娈搁柣搴ㄦ涧閳诲牓鏌?
            new_device: 闂備胶鍎甸弲鈺呭窗濡ゅ懏鍋夐柨婵嗘处婵ジ鏌熼鍡楁湰鏍￠梻浣告啞閼瑰墽绮旈幆鎵冲徔

        Returns:
            bool: 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞婵犲洦鍋愰悹鍥у级椤忊剝绻涢幋鐐村碍婵﹫绠撻、娆撳即閻旈绐為梺鎼炲劀閸愨晛鈧垶鏌ｆ惔鈩冭础闁硅櫕鎹囧畷鐟邦焽婵犳艾妫橀柟绋挎捣椤︻櫄rue闂備焦瀵х粙鎴︽嚐椤栫偛绠氬〒姘ｅ亾鐎规洘鑹鹃埢搴ㄥ箳閺冨偆鍞归梻浣规偠閸庢彃螖缁屽〈se
        """
        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞婵炵偓鐓㈤梺鏂ユ櫅閸燁垳绮婚幒妤佺厵缂佸瀵ч幖鎰版煟閿濆懎鈷旈柟宄邦儔楠炲棜顧佹俊鑼暬閺屻劌鈽夊Ο鍨伃闂佹悶鍔嶉崰鍡涙煕閳╁啯绀夌紒鈧€ｎ喗鐓曢煫鍥ㄦ礀鐢埖銇?
        if new_device is None:
            return True

        # 闂備礁鎼粔鏉懨洪妶澶婇棷鐎规洜濞€瀵粙宕惔鈽嗙唵閻犺櫣鍎ら幖鎰版煙椤旇姤绀堢紒?
        if ':' in str(new_device):
            new_device = str(new_device).split(':')[0]

        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉戝洦鍋愰悹鍥у级椤忥繝姊哄Ч鍥у閻庢凹鍨堕、娆撳即閻旈绐為梺鎼炲劵缂傛氨鎹㈤崱娑欑厵?
        tensor_device = str(the_tensor.device)
        if ':' in tensor_device:
            tensor_device = tensor_device.split(':')[0]

        # 婵犵鈧厖澹曢梻浣告惈鐞氼偊宕曢幘顕呮晩闁哄洨鍠庣欢鐐烘煕閵夈垺娅堥梻浣规偠閸斿本淇婇崣澶嬪€愮€规洏鍎甸弫鍐焵椤掑倷鐒婇柡?
        if tensor_device != new_device:
            # 闂備胶绮〃澶愭煟閿濆倹娅嗙€垫澘瀚板畷鐔煎磹濠电挀U闂佽崵濮抽悞锕傚磿閹跺壙?
            if tensor_device == 'gpu' and new_device == 'cuda':
                return True  # MindSpore闂備焦鐪归崝宀勫吹閺勫闂佽崵濮抽悞锕傚磿閹跺壙鍥╃矙婢跺鍚嬮柣顏嶆灓orch闂備焦鐪归崝宀勫吹婵犵稘A闂備胶顭堢换鎺楀储瑜旈、?
            if tensor_device == 'cuda' and new_device == 'gpu':
                return True  # PyTorch闂備焦鐪归崝宀勫吹婵犵稘A濠电偞鍨堕幐鎼佸箠娣囩殌dSpore闂備焦鐪归崝宀勫吹閺勫闂備胶顭堢换鎺楀储瑜旈、?
            return False
        return True

    def _to_copy(self, the_tensor, new_dtype, new_device):
        """
        濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崒鐐村亹閻犲洤寮堕锟犳⒑濮瑰洤濡奸悗姘煎灦椤㈡瑩寮撮悢椋庣獮闂佹悶鍎滈崟顐紖闂備浇妗ㄩ懗鑸垫櫠濡も偓閻ｅ灚鎷呴搹鐟版殫闁荤姴娲╃亸娆撳焵椤掑嫭鏁辨繛纰变邯椤㈡鎷呯粙璺ㄥ搸

        Args:
            the_tensor: 闂佽崵鍠愬ú鎴澝归崶顬″綊宕卞☉妯碱唹闂侀潧绻堥崹娲偩鏉堚斁鍋撻棃娑掓瀰闂?
            new_dtype: 闂備胶鍎甸弲鈺呭窗濡ゅ懏鍋夐柨婵嗩槸閺嬩線鏌ｅΔ鈧悧鍡欑矈閿斿墽纾奸梺?
            new_device: 闂備胶鍎甸弲鈺呭窗濡ゅ懏鍋夐柨婵嗘处婵ジ鏌熼鍡楁湰鏍?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙綀浜埀顒勬涧閳诲牓鏌?
        """
        from mindspore import Tensor as MSTensor
        from mindspore import ops

        # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崟顒€鏋傞梺绯曞墲椤ㄥ棛绮嬮崼銏㈢＜闂?
        if isinstance(the_tensor, View):
            the_tensor = the_tensor.torch()

        # 闂備礁鎼粔鏉懨洪妶澶婇棷鐎规洜濞€瀵粙宕惔鈽嗙唵閻犺櫣鍎ゅ婵嬫偠濮橆剙鐎?
        if new_device and not isinstance(new_device, str):
            new_device = str(new_device)

        res = the_tensor

        # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崟顒€顎涢梺璇″瀻鐏炴嫎锝夋煛婢跺苯鍓遍柛鎾磋壘閻?
        if not self._is_same_device(the_tensor, new_device):
            if isinstance(the_tensor, Tensor):
                # 濠电偛顕慨瀵哥玻閹硜ch4ms闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸闂備礁鎲＄敮鐐差瀶缁侯様dSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柣娑卞櫍瀹曟粍鎷呴崶锝嗘珚鐎规洘绻堟俊鎼佸疮鎼粹槅鐔?
                ms_tensor = the_tensor.mindspore()
                # 闂備線娼婚懙褰掑垂椤х棴dSpore濠电偞鍨堕幖鈺呭储閸欍儳鏄傞梻浣告啞閺岋綁宕濊箛娑辨晩闁哄洨鍠庣欢?
                res = ms_tensor.to(device=new_device)
                # 闂備礁鎲￠悧鏇㈠箠閹惧嚢澶嬬節閸パ呭€為梺璇叉捣閸斿檺ch4ms Tensor闂備焦瀵х粙鎴︽嚐椤栫偞鍋╅柕濞炬櫅缁€鍌炴煏婵炲灝濡肩紒鐙€鍨堕弻娑樷枎閹邦厽閿璭quires_grad闂佽绻掗崑鐔煎磻閻愬搫鐒?
                requires_grad = getattr(the_tensor, 'requires_grad', False)
                res = Tensor(res, self, requires_grad=requires_grad)
            elif isinstance(the_tensor, MSTensor):
                # 濠电偛顕慨鎾箠娣囩殌dSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸闂備礁鎲＄敮鐐测枔閻庢Μch4ms闁诲酣娼ч埢鍫ユ煕?
                res = Tensor(the_tensor.to(device=new_device), self, requires_grad=False)
            else:
                # 闂佽娴烽弫濠氬焵椤掍胶銆掗柤褰掔畺閺屾稖绠涢弮鈧弸鍕磼椤旀儳鏆楅柣鐘叉穿鐏忔瑩鍩€椤掑倸鍘撮柡浣哥Ф娴狅箓鎮剧仦缁㈠殜闂佽崵濮村ú锕€煤濠婂厾娲锤濡も偓缁犳娊鏌曟径鍫濆缂佷緡鍣ｉ弻?
                try:
                    # 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚閺嬩線鏌ｅΔ鈧悧鍡欑矈閿斿墽纾奸梺?
                    if new_dtype is not None:
                        the_tensor = the_tensor.astype(new_dtype)
                    # 闂備礁鎲￠悧鏇㈠箠閹惧嚢澶嬬節閸愵亖鏋栫紓浣靛妼閺堟即ch4ms Tensor
                    res = Tensor(the_tensor, self, requires_grad=False)
                except Exception as e:
                    logger.warning(f"Failed to convert tensor to new device: {e}")
                    res = the_tensor

        # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褎鐎梺缁橆殔閻楀棛绮婇敂鍓х＜闂佽閰ｉ弨鍗烆焽椤忓牜鏁嗗ù锝囶焾缁?
        if new_dtype is not None:
            # 闂?torch dtype 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳?mindspore dtype
            ms_dtype = new_dtype
            # 婵犵鈧厖澹曢梻浣告惈鐞氼偊宕曢幓鎹綁骞栨担姝屝曢梺鎸庢婵倗鐟?torch dtype闂備焦瀵х粙鎴︽偋閹捐鐒靛ǎ鍥閹广垽宕橀妸搴㈢洴閸┾偓鐎殿喖顭锋俊鐑芥晜閸欘偓绠撻弻娑橆潩閸撗呮殸濠电姭鍋撶€殿喕鍗抽幃鈺呮嚑椤掍緡鍟呴梺璇插缁嬫帡鏌涘锝呬壕濠电偞鍨堕幖鈺呭矗韫囨洘顫?
            if new_dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                ms_dtype = mappings.TORCH_DTYPE_TO_MINDSPORE[new_dtype]
            
            # 婵犵鈧厖澹曢梻浣告惈鐞氼偊宕曢幓鎹綁骞栨担姝屝曢梺鎸庢礀閸婅绂掑鈧幃鐑藉即濮橆厾銈板┑鐐存綑濡繈鐛?
            if hasattr(res, 'dtype'):
                current_dtype = res.dtype
                # 闂佽绻愮换鎰涘Δ鍐閻庯綆鍠栫粈?dtype 濠电偞鍨跺濠氬窗閺囩伝褰掑幢濞戞顔夊銈庡亞椤?mindspore dtype 闂佸搫顦弲婊呯矙閺嶎厹鈧線骞嬪顒佸浮瀵噣宕堕埡鍐春
                current_ms_dtype = current_dtype
                if current_dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                    current_ms_dtype = mappings.TORCH_DTYPE_TO_MINDSPORE[current_dtype]
                
                # 婵犳鍣徊鎯涙担鐑橆偨婵犻潧娲︽慨婊勩亜閹哄秶顦﹂幖鏉戯躬閺屾稑顫濋浣瑰闯濠?dtype
                if current_ms_dtype != ms_dtype:
                    if isinstance(res, Tensor):
                        # 闂佽娴烽弫鎼佹偩閻栧獰ch4ms闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬮柟宄版噽閹瑰嫰濡搁敂鑺ヮ吂astype闂備焦瀵х粙鎴炵附閺冨倹顫曢柛顐ｆ礀缁€?mindspore dtype
                        res = res.apply_mindspore(ops.cast, ms_dtype)
                    elif hasattr(res, 'astype'):
                        # 闂佽娴烽弫鎼佸箠閹捐鐭楅柣鎰靛墰椤╃兘鏌″畵顔兼噽閸婄偤姊绘担鐟扮祷缂佺粯甯為幃顔肩暦閸︻厸鍋撻敐鍌涙珔闁宠绻橀弻锝夊煑閳哄倹鐣穝type
                        res = res.astype(ms_dtype)

        return res

    def get_and_rotate_prng_key(self,
                                generator: Optional[torch.Generator] = None):
        """闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墰瀹撲線鏌ょ粙璺ㄤ粵闂佸搫顦遍崑鐔煎箖閺勫硟G闂佽閰ｅ褍螞濠靛绠?

        Args:
            generator: 闂備礁鎲￠悷顖炲垂閸洖鐒靛┑鐐茬墛閸樼磱Torch闂傚倸鍊搁幊搴ｆ崲閹存績鏀﹂柍褜鍓熼弻鈩冩媴閻熼偊妫嗛梺杞扮劍閹瑰洭鐛€ｎ喖绠涢柣?

        Returns:
            PRNG闂佽閰ｅ褍螞濠靛绠?
        """
        # 闂備胶鍎甸弲娑㈡偤閵娧勬殰閻庢稒蓱娴溿倝鏌￠崒娑橆嚋缂佲偓閳ь剟姊烘潪鎵槮闁宦板姂瀵娊鎮㈤搹鍦厠閻庡箍鍎遍幊鎰板箺瀹ュ鐓ユ繛鎴烆焾鐎氱増绻濋埀顒勬偑缁涚殌dSpore濠电偞鍨堕幖鈺呭储閻戞绠鹃柛銉墯閸嬨劑鏌曟繝蹇涙婵炲牆顭烽弻鈩冪瑹閳ь剛绱撳鍡樷拹缂佸顦叅闂備礁鎼悧鎰枍閿濆缍栭柟鐑樻煛閸?
        if generator is not None:
            return generator.initial_seed() % (2 ** 31)
        return self.param.get_and_rotate_prng_key()

    def _handle_tensor_constructor(self, op_name, args, kwargs, force_mindspore=False):
        """
        濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崒鐐村亹閻犲洤寮堕锟犳⒑閸濆嫷鍎忛悗姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎梺鍦暩閺嗙娀鏌ｉ悩宸剰闁哥喍鍗冲?

        Args:
            op_name: 闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墕鐟欙妇鈧箍鍎卞▔锕傛倷绾版ê浜炬繛鎴炵懇椤㈡牗鎷呴崷顓涙灃闂佸憡鐟ラˇ顖炴倶濡ゅ懏鐓曢柟杈剧到琚氶梺鍝勬閸犳捇鍩€椤掑倹鏆╅梺?
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?
            force_mindspore: 闁诲骸鐏氶幆鍫ユ煕閳哄偆娈曢柟宄版噽閹瑰嫰濡搁敂鑺ヮ吂torch4ms闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕规總鍝ュ彄?

        Returns:
            闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鍓х帛閸庡秹鏌涢弴鐘测偓鐐烘⒒?
        """
        # 闂佽崵鍠愰悷銉р偓姘煎灣閳ь剙鐏氶悧鐘茬暦閻樿鍐€闁靛闄勯崕銉︾箾鏉堝墽绋荤紒顔肩焸楠炲啴寮撮悩鐢电厠?
        op_name_str = _name_of_func(op_name) if callable(op_name) else op_name
        
        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉㈡櫆婵ジ鏌熼鍡楁湰鏍￠梻浣告啞閻熴儵宕愯ぐ鎺戞辈?
        device = kwargs.get("device")
        
        if force_mindspore:
            should_use_torch4ms = True
        else:
            should_use_torch4ms = self._should_use_torch4ms_tensor(device)
            if (not should_use_torch4ms) and op_name_str in (
                "full",
                "full_like",
                "zeros",
                "zeros_like",
                "ones",
                "ones_like",
                "empty",
                "empty_like",
                "rand",
                "randn",
                "randint",
                "arange",
            ):
                should_use_torch4ms = True
        
        if should_use_torch4ms:
            # 缂傚倷绀侀ˇ顖涚箾閸涱厾鈹峞vice闂備礁鎲￠悷銉╁磹瑜版帒姹查柣鏂垮悑閺咁剛鈧厜鍋撻柛鏇ㄤ簽缁辨岸姊虹粙璺ㄧ缁绢収鏆塗orch闂備胶鍎甸弲娑㈡偤閵娧勬殰閻庢稒锚缁剁偤鏌涢弴鐐╁亾?
            if device and str(device).lower() == 'mindspore':
                kwargs.pop('device', None)
            
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褎妲梺缁樺灦钃遍柟鐤含閳ь剟娼ч埢鍫ユ煕閿濆棙銇濈€殿喗鎮傚畷鐔煎磻閹剧粯鍋愰柟缁樺笚閻︼綁姊烘潪鎵妽濠㈢懓妫楅埢鎾诲箣閿旇棄浜遍柣鐔哥懃鐎氼噣寮抽弴銏＄厵闁瑰啿閰ｅ畷?
            requires_grad = kwargs.get("requires_grad", False)
            res = None
            
            try:
                # 闂佽绻愮换鎴犳崲閸℃稒鍎婇柟鐐藉灩閻ｏ繝寮剁捄銊﹀仹闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄥ€甸崑鎾绘偨閸偄娈岀紓浣靛妽閻擄繝骞嗛崘顔肩闁哄绮欓弻?
                op = self._get_op_or_decomp(op_name_str)
                
                # 闂佽崵濮崇粈浣规櫠娴犲鍋柛鈩冪⊕閸嬫繃銇勯弽銊ュ毈闁哄棙妫冮弻娑樷枎韫囨挴鍋撹ぐ鎺戞辈?
                if op.needs_env:
                    kwargs['env'] = self
                
                # 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚閻鏌涚仦鍓р姇婵炲牆鐖奸弻娑㈠箳閺冣偓椤庣€抧dSpore闂備礁鎼粔鍫曞储瑜忓Σ?
                if op.is_mindspore_function:
                    (args, kwargs) = self.t2ms_iso((args, kwargs))
                
                # 闂備礁婀遍悷鎶藉幢閳哄倹鏉搁梻浣烘嚀閻忔繄绮斿畷鍥╃?
                res = op.func(*args, **kwargs)
                
                # 闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柤纰卞墰绾惧ジ鏌熼幆褜鍤熷ù婊庡灠閳藉骞橀崜浣圭槕orch4ms Tensor
                res = self.ms2t_iso(res)
            except OperatorNotFound:
                # 濠电偞鍨堕幐鎼佸箹椤愶附鍋勯柍褜鍓熼弻锟犲醇椤愩垹顫╃紓浣稿船閻栧ジ寮诲畝鍐杸闁哄啫鍊甸崑鎾诲蓟閸涘瓨鍋愰柟缁樺笚閻︼綁姊烘潪鎷屽厡濠⒀勵殜瀹曞憡绻濋崶褏顦梺缁樏悘姘辩棯椤栫偞鐓欓柟顓熷笒閸旀岸鏌ｉ妶鍛伃闁?
                if op_name_str == 'tensor':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.tensor闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    data = args[0] if args else kwargs.get('data')
                    dtype = kwargs.get('dtype')
                    
                    # 闂佽绻愮换鎰涘▎鎾虫辈闁绘梻鍘х粻鍙夈亜閺冣偓鐎笛呯矈椤曗偓閺岀喓鎷犻埄鍐獢闁荤姵鍔楅崗淇皀dSpore闁诲酣娼ч埢鍫ユ煕?
                    if isinstance(data, (list, tuple)):
                        data = np.array(data)
                    if isinstance(data, np.ndarray):
                        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                        if dtype:
                            data = data.astype(mappings.t2ms_dtype(dtype))
                        res = ms_Tensor(data)
                    elif isinstance(data, (int, float)):
                        res = ms_Tensor(np.array([data]))
                    elif isinstance(data, torch.Tensor):
                        # 濠电偛顕慨瀛樼瑹濮婄洨orch闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸
                        res = ms_Tensor(data.detach().numpy())
                elif op_name_str == 'ones':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.ones闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    size = args[0] if args else kwargs.get('size')
                    dtype = kwargs.get('dtype', torch.float32)
                    # 闂備胶顭堢换鎰版偋閸℃稑鍨傞柛妤冨仜鐓ら悽顖涚洴閹鎷呴棃娑掑亾濡ゅ啯鍋栫€规洖婀遍埀顒婄悼閺嗙垔umpy闂備浇妗ㄩ悞锔界珶閸℃瑥鍨濈€广儱顦伴弲顒傗偓鍏夊亾闁逞屽墴瀹曟繆顦圭€规洏鍎查幆鏃堝Χ閸℃瑣鍋栭梻浣侯攰椤曟牕顭块埀顒勬偣閹邦喖鍘抜ndSpore闁诲酣娼ч埢鍫ユ煕?
                    np_array = np.ones(size, dtype=np.float32)
                    res = ms_Tensor(np_array)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                    if dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                        res = res.astype(mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])
                elif op_name_str == 'zeros':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.zeros闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    size = args[0] if args else kwargs.get('size')
                    dtype = kwargs.get('dtype', torch.float32)
                    # 闂備胶顭堢换鎰版偋閸℃稑鍨傞柛妤冨仜鐓ら悽顖涚洴閹鎷呴棃娑掑亾濡ゅ啯鍋栫€规洖婀遍埀顒婄悼閺嗙垔umpy闂備浇妗ㄩ悞锔界珶閸℃瑥鍨濈€广儱顦伴弲顒傗偓鍏夊亾闁逞屽墴瀹曟繆顦圭€规洏鍎查幆鏃堝Χ閸℃瑣鍋栭梻浣侯攰椤曟牕顭块埀顒勬偣閹邦喖鍘抜ndSpore闁诲酣娼ч埢鍫ユ煕?
                    np_array = np.zeros(size, dtype=np.float32)
                    res = ms_Tensor(np_array)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                    if dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                        res = res.astype(mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])
                elif op_name_str == 'empty':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.empty闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    size = args[0] if args else kwargs.get('size')
                    dtype = kwargs.get('dtype', torch.float32)
                    # 闂備胶顭堢换鎰版偋閸℃稑鍨傞柛妤冨仜鐓ら悽顖涚洴閹鎷呴棃娑掑亾濡ゅ啯鍋栫€规洖婀遍埀顒婄悼閺嗙垔umpy闂備浇妗ㄩ悞锔界珶閸℃瑥鍨濈€广儱顦伴弲顒傗偓鍏夊亾闁逞屽墴瀹曟繆顦圭€规洏鍎查幆鏃堝Χ閸℃瑣鍋栭梻浣侯攰椤曟牕顭块埀顒勬偣閹邦喖鍘抜ndSpore闁诲酣娼ч埢鍫ユ煕?
                    np_array = np.empty(size, dtype=np.float32)
                    res = ms_Tensor(np_array)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                    if dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                        res = res.astype(mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])
                elif op_name_str == 'rand':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.rand闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    size = args[0] if args else kwargs.get('size')
                    dtype = kwargs.get('dtype', torch.float32)
                    # 闂備胶顭堢换鎰版偋閸℃稑鍨傞柛妤冨仜鐓ら悽顖涚洴閹鎷呴棃娑掑亾濡ゅ啯鍋栫€规洖婀遍埀顒婄悼閺嗙垔umpy闂備浇妗ㄩ悞锔界珶閸℃瑥鍨濈€广儱顦伴弲顒傗偓鍏夊亾闁逞屽墴瀹曟繆顦圭€规洏鍎查幆鏃堝Χ閸℃瑣鍋栭梻浣侯攰椤曟牕顭块埀顒勬偣閹邦喖鍘抜ndSpore闁诲酣娼ч埢鍫ユ煕?
                    np_array = np.random.rand(*size).astype(np.float32)
                    res = ms_Tensor(np_array)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                    if dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                        res = res.astype(mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])
                elif op_name_str == 'randn':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.randn闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    # torch.randn 闂備礁鎲￠悷顖炲垂椤栨稓顩查柟鐑橆殔缁犳娊鏌曟径鍫濆姎缂傚秮鍋撳┑鐘灱閸╂牠鎯岄鈧弻灞筋煥閸曨剙顎撻悗骞垮劚濞层劑寮搁崒鐐寸厱婵炲棗绻愰埀顒€缍婂鎶芥偄閻撳海顓洪梺鍝勭▌婵″洦绻涢幋鐐村暗閻忓繒娅e闂備胶顭堢换鎰板疮閹殿喖鍨?
                    if args and isinstance(args[0], (tuple, list)):
                        size = args[0]
                    elif args:
                        # 濠电姰鍨奸崺鏍儗椤曗偓閺屽苯顭ㄩ崟顒€顎撻悗骞垮劚濞层劑寮搁崒鐐寸厱婵炲棗绻愰埀顒€缍婂鎶芥偄閸忓吋娅栭柣蹇曞仧閻℃柨煤?torch.randn(2, 3, 10)
                        size = args
                    else:
                        size = kwargs.get('size', ())
                    dtype = kwargs.get('dtype', torch.float32)
                    # 闂備胶顭堢换鎰版偋閸℃稑鍨傞柛妤冨仜鐓ら悽顖涚洴閹鎷呴棃娑掑亾濡ゅ啯鍋栫€规洖婀遍埀顒婄悼閺嗙垔umpy闂備浇妗ㄩ悞锔界珶閸℃瑥鍨濈€广儱顦伴弲顒傗偓鍏夊亾闁逞屽墴瀹曟繆顦圭€规洏鍎查幆鏃堝Χ閸℃瑣鍋栭梻浣侯攰椤曟牕顭块埀顒勬偣閹邦喖鍘抜ndSpore闁诲酣娼ч埢鍫ユ煕?
                    np_array = np.random.randn(*size).astype(np.float32)
                    res = ms_Tensor(np_array)
                    # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顔岄梺瑙勫缁绘垶绻涚€涙鐭婇柟鐣岀＊ype闂備焦瀵х粙鎴︽儗娴ｈ褰掑幢濞戞顔夊銈庡亞椤︿即鏌ｆ惔锝嗘毄闁硅櫕鎸鹃懞閬嶆嚑椤掑倸鏆楅柣鐘叉穿鐏忔瑩鍩€?
                    if dtype in mappings.TORCH_DTYPE_TO_MINDSPORE:
                        res = res.astype(mappings.TORCH_DTYPE_TO_MINDSPORE[dtype])
                elif op_name_str == 'full':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.full闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?                    size = args[0] if len(args) > 0 else kwargs.get('size')
                    fill_value = args[1] if len(args) > 1 else kwargs.get('fill_value')
                    dtype = kwargs.get('dtype')
                    if dtype:
                        fill_value = mappings.t2ms_dtype(dtype)(fill_value)
                    res = ms_Tensor(np.full(size, fill_value))
                elif op_name_str == 'arange':
                    # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯淇婇弰绲ヽh.arange闂備礁鎼鍛偓姘嵆閸┾偓濠殿喗鎸冲畷鐢告焼瀹ュ懏鐎?
                    start = args[0] if len(args) > 0 else kwargs.get('start', 0)
                    end = args[1] if len(args) > 1 else kwargs.get('end')
                    step = args[2] if len(args) > 2 else kwargs.get('step', 1)
                    dtype = kwargs.get('dtype')
                    if dtype:
                        dtype = mappings.t2ms_dtype(dtype)
                    else:
                        dtype = np.float32
                    res = ms_Tensor(np.arange(start, end, step, dtype=dtype))
            
            # 闂備礁鎲￠悧鏇㈠箠閹惧嚢澶嬬節閸曨厾锛滈梺瑙勫劤椤曨厽绂嶉姘ｆ闁规儳澧庡В鍞巖ch4ms闁诲酣娼ч埢鍫ユ煕?
            if isinstance(res, ms_Tensor):
                res = Tensor(res, self, requires_grad)
            
            return res
        else:
            # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞鐎ｎ兘鏋栭悗骞垮劚閹虫劗鈧懓顦甸幃褰掑炊閵夈儱濮嶆繝鐢靛仜濞差參骞冩禒瀣厸闁汇劋璐璫h4ms闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柡浣哥Ф娴狅箓鎮℃惔妯荤€奸梻浣筋嚙婵″ジ鎮介娑樹缓闂佺粯鍨归～顧歰rch濠电姰鍨煎▔娑氣偓姘煎櫍楠?
            with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墮閸屻劑鏌ｉ弬娆炬疇婵炲吋銆巠Torch闂備礁鎲￠崹鍏兼叏閵堝姹?
                if isinstance(op_name, str):
                    # 濠电偛顕慨瀵哥玻閹硜ch婵犵妾ч崑鎾绘惞椤愵澀娣梻浣稿悑閸庢娊宕查懠韬蹭汗闁搞儮鏂侀崑鎾绘偨閸偄娈岀紓浣靛妽閻撯€崇暦濞嗘挻鍤嶉柕澶涢檮椤?
                    if hasattr(torch, op_name_str):
                        func = getattr(torch, op_name_str)
                    else:
                        raise RuntimeError(f"PyTorch function {op_name_str} not found")
                else:
                    func = op_name
                
                return func(*args, **kwargs)

    def _tensor_to(self, args, kwargs):
        """
        濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崒鐐村亹閻犲洤寮堕锟犳⒑濮瑰洤濡煎褎娼ｉ梻浣告惈閸婄晫鐥?

        Args:
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙綀浜埀顒勬涧閳诲牓鏌?
        """
        # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墯閸庡孩銇勯弮鍌涙珪闁搞劏鍋愰埀顒勬涧閳诲牓鏌?
        the_tensor = args[0] if args else None
        if the_tensor is None:
            raise ValueError("Tensor 'to' method requires a tensor as first argument")

        # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褏鐓戦梺绋挎湰缁嬫帒鈻撻崼鏇熺叆婵炴垶顭囬悞椋庣磼鐠囨彃鏆欓梺闈涚墕濡绮╅幘顔藉仺闁哥噥鍋婇幆鍐偨缁嬭法锛欓梺缁樻尭妤犵螞濮椻偓閺?
        filtered_args = list(filter(lambda x: not isinstance(x, bool), args[1:]))

        # 闂佽崵鍠愰悷杈╁緤妤ｅ啯鍊电紒鍙夌煚vice闂備礁鎲＄划宀勬偩绾pe闂備礁鎲￠悷銉╁磹瑜版帒姹?
        device = None
        dtype = None

        def _classify_to_arg(v):
            if v is None:
                return None, None
            if isinstance(v, (str, torch.device)) or hasattr(v, "device_id"):
                return v, None
            if isinstance(v, torch.dtype):
                return None, v
            return None, None

        if len(filtered_args) >= 1:
            dev0, dt0 = _classify_to_arg(filtered_args[0])
            if dev0 is not None:
                device = dev0
            if dt0 is not None:
                dtype = dt0

        if len(filtered_args) >= 2:
            dev1, dt1 = _classify_to_arg(filtered_args[1])
            if dev1 is not None:
                device = dev1
            if dt1 is not None:
                dtype = dt1

        # 濠电偛顕慨瀵哥玻閸婂儭rgs濠电偞鍨堕幖鈺呭矗閳ь剚顨ラ悙鑼鐎规洩缍佸鑸电▕閻涒偓ice闂備礁鎲＄划宀勬偩绾pe
        if 'device' in kwargs:
            device = kwargs['device']
        if 'dtype' in kwargs:
            dtype = kwargs['dtype']

        return self._to_copy(the_tensor, dtype, device)

    def dispatch(self, op_name, types=None, args=(), kwargs=None):
        """
        闂備礁鎼粔鍓佺磼濞差亞鐣虹€规洘宀稿畷鍗炍旈埀顒傚緤濞差亝鐓曢柟杈剧到琚氶梺鍝勬閸犳牠寮鍥︽勃缂佹稑顑嗚ⅸ闂備浇宕甸崑娑樜涘▎鎾崇闂佸灝顑嗘刊瀛樼節婵犲倹鍣洪柣锝変憾瀵爼鎮滈崱妤€顫悗瑙勬礃閻撯€崇暦椤忓棔娌柟顖嗏偓閹稿啴鏌?

        Args:
            op_name: 闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墕鐟欙妇鈧箍鍎卞▔锕傛倷閸濆嫮顓洪梺鍝勮癁閸愨晝妲梻浣芥〃閻掞箑顭垮鈧、姘跺箰?
            types: 闂備礁鎲￠悷銉╁磹瑜版帒姹查柣鏃囨鐏忕敻鎮归崶顏勭毢闁逞屽墰閸忔ê鐣峰顑╂棃宕熼埞鎯т壕?
            args: 濠电偠鎻徊鐣岀矓閸洘鍋柛鈩冪☉閻鏌涚仦鍓р姇婵?
            kwargs: 闂備胶顭堢换鎴炵箾婵犲洤鏋侀柍褜鍓氱粙鎺斺偓娈垮枛閺?

        Returns:
            闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄧ墕缁犮儳鎲搁幋锔衡偓渚€骞嬮悩鐢碉紲闂佽鍎抽顓熺?
        """
        kwargs = kwargs or {}

        # 闂佽崵鍠愰悷銉р偓姘煎灣閳ь剙鐏氶悧鐘茬暦閻樿鍐€闁靛闄勯崕銉︾箾鏉堝墽绋荤紒顔肩焸楠炲啴寮撮悩鐢电厠?
        op_name_str = _name_of_func(op_name)

        # Compatibility bridge: native torch tensor indexed by torch4ms tensor
        # (e.g. x[idx] where x is torch.Tensor and idx is torch4ms.Tensor).
        # Route to native torch indexing with indices converted back to torch tensors.
        if op_name_str in ("aten.index.Tensor", "index.Tensor"):
            def _to_torch_index(v):
                if isinstance(v, Tensor):
                    return self.ms2t_copy(v._elem)
                if isinstance(v, ms_Tensor):
                    return self.ms2t_copy(v)
                if isinstance(v, tuple):
                    return tuple(_to_torch_index(x) for x in v)
                if isinstance(v, list):
                    return [_to_torch_index(x) for x in v]
                if isinstance(v, slice):
                    return slice(_to_torch_index(v.start), _to_torch_index(v.stop), _to_torch_index(v.step))
                return v

            if args and isinstance(args[0], torch.Tensor) and not isinstance(args[0], Tensor):
                with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                    native_x = args[0]
                    native_indices = _to_torch_index(args[1]) if len(args) > 1 else ()
                    return native_x[native_indices]

        # 闂備胶绮〃澶愭煟閿濆倹娅嗙€垫澘瀚板畷鐔煎磹閻愮鍋撻棃娑掓瀰闂侀潻绲惧钘夘嚕閹间礁绀嬮柛瀣崌閹晠骞撻幒鎾舵И闂?
        if op_name_str in TENSOR_CONSTRUCTORS:
            return self._handle_tensor_constructor(op_name_str, args, kwargs)

        # 闂備胶绮〃澶愭煟閿濆倹娅嗙€垫澘瀚板畷鐔煎磹閻庣劇闂備礁鎼崐鐣岀棯椤撶偟鍩ｇ€规洦浜滈悾婵嬪焵椤掆偓闇夊鑸靛姇缁€鍌炴煣韫囨柨鍔屽┑?
        # 闂備礁鎲￠悧鏇犵礊婵犲洤鍌ㄩ柕鍫濇礌閸嬫捇鎮烽悧鍫熸嫳闂佸搫妫寸紞浣哥暦閵夈儺鍚嬮柛銉ユ閸嬨倝鐛€ｎ喖鍐€闁挎柨澧介幉褰掓煟閵忋垻鏆犻梺鍦劜缁绘繂鐣烽妷銉悑闁搞儻绲鹃弲鐐烘⒒閸屾艾鈧憡绻涢崼鐔风伌鐎规洏鍎遍濂稿炊?
        base_op_name = op_name_str.split(".")[-1] if "." in op_name_str else op_name_str
        if op_name_str in ("to", "_to_copy", "lift_fresh") or base_op_name in ("to", "_to_copy", "lift_fresh"):
            return self._tensor_to(args, kwargs)

        if op_name_str == "_parse_to" or base_op_name == "_parse_to":
            def _to_native(v):
                if isinstance(v, Tensor):
                    return self.ms2t_copy(v._elem)
                if isinstance(v, View):
                    return v.torch()
                return v

            native_args = tuple(_to_native(a) for a in args)
            native_kwargs = {k: _to_native(v) for k, v in (kwargs or {}).items()}
            with mode_utils.no_dispatch(), torch._C.DisableTorchFunction():
                return op_name(*native_args, **native_kwargs)

        if op_name_str == "random_" or base_op_name == "random_":
            if args and isinstance(args[0], Tensor):
                inp = args[0]
                from_ = kwargs.get("from_", kwargs.get("from", 0)) if kwargs else 0
                to = kwargs.get("to", None) if kwargs else None
                shape = tuple(int(s) for s in inp.shape)
                low = int(from_)
                high = int(to) if to is not None else (2**31 - 1)
                if high <= low:
                    high = low + 1
                arr = np.random.randint(low=low, high=high, size=shape, dtype=np.int64)
                out = ms_Tensor(arr)
                out = ops.cast(out, inp._elem.dtype)
                if hasattr(ops, "assign"):
                    ops.assign(inp._elem, out)
                    return inp
                inp._elem = out
                return inp

        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顦╅梺鍏间航閸庢彃鈻撶捄琛℃闁规儳纾皬缂傚倸绉靛Λ鍐箖娴犲惟闁靛牆娲╂竟姗€鎮楅棃娑掓瀰闂侀潻绲块崕銈囩矙婢舵劕妫橀柛鎾楀懏鍠掗梻浣告惈鐎氱兘宕归柆宥嗗€甸柡灞芥嚇閹晠骞撻幒鎾舵И闂備浇妗ㄧ粈浣规償濠婂懏顫曟繝闈涚墔閻掑﹥绻濋棃娑冲姛婵¤尙顭堥湁闁挎繂鐗婄涵鍫曟煛娴ｉ潧鈧繂鐣峰Δ鍛亗閹兼惌鍠栭弲锝夋煟?
        tensor_args = [
            t for t in list(args) if isinstance(t, (Tensor, ms_Tensor))
        ]

        def is_not_torch4ms_tensor(x):
            return not isinstance(x, Tensor) and not isinstance(x, View)

        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剛顓奸梺閫炲啫鐝樻繝銏ｆ硾閿曪箓鎮欐繝鍥ㄢ拺闁圭粯甯炵粻鎵偓娈垮枛閺嬩礁霉閸忓吋缍戦柛妯绘綑閳藉骞樺畷鍥嗭絾淇婇懠顒変槐orch4ms闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柡浣哥Ф娴狅箓鎮剧仦缁㈠殜闂佽崵濮村ú锕€煤閹寸偟绠鹃柛銉墯閸嬨劑鏌曟繛鍨姎闁哄們鍥ㄧ厽闁靛繈鍨归弸搴亜閿旇娅婇柟?
        if tensor_args and all(is_not_torch4ms_tensor(t) for t in tensor_args):
            # 闂佸搫顦弲婊堟偡閳哄懎闂柣鎴ｆ閻銇勯弽銊ф噥缂併劎澧楃换娑㈡晲閸喐鍙忛柣鎰惈缁€鍌炴煟閹惧啿鐦ㄩ柛鐔锋喘閹﹢鎮欓幓鎺嗗亾閹间絸鍥煛閸涱喖浠╅梺绯曞墲閿氶柣蹇旑殜閺岀喖鎳滈悽纰樻闂佹悶鍊濆畷鎺戭潩閸楃偟鍘?
            raise NotImplementedError(f"Native execution not implemented for {op_name_str}")

        # 濠电偠鎻紞鈧繛澶嬫礋瀵帵ndSpore闂備焦鐪归崝宀€鈧凹鍙冨濠氭偄閻ゎ垳鐤€闁瑰灝鍟ⅸ闂備浇宕甸崑娑樜涘▎鎾崇闂佸灝顑嗘刊?
        try:
            # 闂備礁鍚嬮崕鎶藉床閼艰翰浜归柛銉墮缁犺偐鈧箍鍎辩€氼喚绮欐繝鍥ㄥ€甸柣銏犵仛閸も偓缂備降鍔嶉悡锟犲箚閸愵喖绀嬮柡澶夌矙閺岋絽顭ㄩ崘銊х泿缂備浇椴搁悷锔锯偓闈涖偢閹晠鎮滈埡浣峰闂佸湱鍎ら崹闈浶掗幇鐗堢厸濞达綀顫夌欢鍙夈亜閺囩喎顕￠梻鍕喘閸┾偓濠靛倹姊荤划顓熷緞閹邦剙寮峰銈嗙墬濮樸劑骞楅悢铏圭＜婵°倕顑囩槐浼存偡閺囩偞顥㈤柡?
            op = self._get_op_or_decomp(op_name)

            # 濠电儑绲藉ú锔炬崲閸岀偞鍋ら柕濞炬櫅閸屻劑鏌ｉ弬娆炬疇婵炲吋顨婇弻娑樷枎韫囨挴鍋撹ぐ鎺戞辈闁绘柨鍚嬮崑銊╂煏婵炲灝鈧鎳濇ィ鍐╁仯閻庯綆浜滈弳銏ゆ煟?
            old_args, old_kwargs = args, kwargs

            try:
                if not op.is_view_op:
                    args, kwargs = self.v2t_iso((args, kwargs))

                with self:
                    if self.param.autocast_dtype is not None:
                        # MindSpore闂備焦鐪归崝宀€鈧凹鍨跺畷闈涱煥閸繄顦梺闈涱煭缁犳帞绮氶崸妤佺厱婵﹩鍓涙晶銏㈢磼閵婏箑顕滈柟顖涙閺佸啴鍩€椤掑媻鍥煛閸涱喖浠?
                        autocast_policy = amp.autocast_policy.get(op_name_str)
                        if autocast_policy is not None:
                            args, kwargs = amp.execute_policy(autocast_policy, args, kwargs,
                                                              self.param.autocast_dtype)

                if op.is_mindspore_function:
                    args, kwargs = self.t2ms_iso((args, kwargs))
            except AssertionError:
                if self.config.debug_mixed_tensor:
                    # 闂備線娼荤拹鐔煎礉韫囨稒鍎嶉柣鏃傚劋鐎氭岸鏌￠崶鈺佹杸濞达絾鐡曠粻娑欐償閿濆洦鍟撮梺鍝勵槴閺呮粎绮欓幋锕€鐭楅柛鈩冪☉濡ɑ銇勯幘璺盒㈠ù?
                    print(f"Assertion error in dispatch for {op_name_str}")
                    import pdb  # 闁诲骸鐏氱粈鈧梺鍛婄懃濡盯骞忛锕€绀冩俊鎻掓啞娣囧﹪鍩€椤掑啯鐝柛?
                    pdb.set_trace()  # 闂佸搫顦弲婊呯矙閹达箑鐭楅柛鈩冪懄鐎氼剟鏌涢幇顓夛箓姊洪崫鍕簽闁告﹢绠栧畷?
                else:
                    raise
            except Exception as e:  # 闂備礁鎼崐鐟邦熆濮椻偓璺柛鎰靛枟閻掔粯鎱ㄥΟ鍧楀摵闁哄棗绻掗埀顒勬涧閳ь剚鎮傞幃銉╂嚋闂堟稓绐為梺鍛婃礀閳?
                if self.config.debug_mixed_tensor:
                    print(f"Unexpected error in dispatch for {op_name_str}: {str(e)}")
                    import pdb
                    pdb.set_trace()
                else:
                    raise

            if op.needs_env:
                kwargs["env"] = self

            if op.is_mindspore_function:
                res = op.func(*args, **kwargs)
            else:
                # 闂備礁婀遍悷鎶藉幢閳哄倹鏉搁梻鍌氬€搁悧濠冩償缁屾姧dSpore闂備礁鎲￠崹鍏兼叏閵堝姹?
                res = op.func(*args, **kwargs)

            if op.is_mindspore_function:
                res = self.ms2t_iso(res)

            if self.config.force_materialize_views and isinstance(res, View):
                res = res.torch()

            if self.config.debug_accuracy_for_each_op:
                debug_accuracy(op_name_str, old_args, old_kwargs, res)
            return res
        except OperatorNotFound:
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崟顓濈瑝濠德板€愰崑鎾绘煟閳╁啰鎳囩€殿喚鏁婚、鏃堝川椤撱垺鐓曢柟鐑樻尭椤ュ绻涢崼鐔风伌妤犵偛妫濆畷銊╁几?
            raise
        except Exception as e:
            # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶褏顦ч梺鍝勭墢閺佹悂鏌ч崒鐐寸厱婵炲棙锚閻忋儵鏌涜箛鏃撹€块柟顖氬暣瀹曠喓澹曟禒瀣仺?
            logger.error(f"Error during dispatch of {op_name_str}: {str(e)}")
            raise

    def enable_mindspore_handlers(self):
        """
        闂備礁鎲￠崙褰掑垂閹惰棄鏋乮ndSpore闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ｅ亾鐎垫澘瀚板畷鐔煎磹閻愮儤鐓涢柛顐ｇ箖閹牓鏌?

        闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤︻噣姊洪崨濠傚毈闁搞劍濞婂?PyTorch 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囧仱閻旂厧鐏崇€规洖娲ㄩ、鍛存⒑閸涘﹦鐭婇柤娲诲灦瀹曡鎯旈妸銉х厬闂佺懓顕导锝嗘媴濮濆瞼鐤€闁哄啠鍋撻梻鍕Ч閺岀喖宕欓妶澶嬵€嶉梺绯曟櫅閹虫﹢鐛▎蹇ｅ悑闁告洦鍘鹃埢鏇㈡⒑?
        """
        # 闂佸搫顦弲婊呯矙閹达箑鐭楅柛鈩冪☉缁€鍡涙煕閳╁喚娈旂紒鑼劋娣囧﹪鍩€椤掆偓绾绢厾娑甸埀顒勬⒑閸涘﹦鐭婇柤娲诲灦瀹曠敻鏌嗗鍛€梺缁橆殔閻擃剚鎷呭宀€鐤€闁靛／鍜佹П闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤?
        self._dispatch_mode.__enter__()
        self._function_mode.__enter__()
        # 闂備礁鎼粔鏉懨洪埡鍜佹晩闁搞儺鍓氶崑婵囥亜閺嶃劌鍤柡鍡樻煥閳藉骞橀搹顐ｅ創闂佽鍨伴柊锝夊箖娴犲惟鐟滃秶鐟ч梻?
        self.enabled = True

    def disable_mindspore_handlers(self, *exc):
        """
        缂傚倷绀侀崐鐑芥嚄閸洖鏋乮ndSpore闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ｅ亾鐎垫澘瀚板畷鐔煎磹閻愮儤鐓涢柛顐ｇ箖閹牓鏌?

        闂備礁鎲￠悷銉╁磹娴犲鐒?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤︻喚绱撴担绋库偓鐑芥嚄閸洖鏋?PyTorch 闂備礁鎲￠崹鍏兼叏閵堝姹查柣鏃囧仱閻旂厧鐏崇€规洖娲ㄩ、鍛存⒑閸涘﹦鐭婇柤娲诲灦瀹曡鎯旈妸銉х厬闂佺懓顕导锝嗘媴濮濆瞼鐤€閻庯急鍐у?

        Args:
            *exc: 闁诲酣娼ч埀顒佹倐閹儵鎳滈悽纰樻敵闂佹枼鏅涢崯鈺冩閺嶎厽鐓ユ繛鎴烆焽婢с垽鎮跺顒€鐎柣搴祷閸斿宕戦幘瀛樺缂侇垱娲栨禍鍓х磼濡ゅ嫨鈧偓闁稿鎸婚幏鍛村川婵犲嫷妲繝鐢靛鐏炵晫浼堢紓?
        """
        # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞婵炵偓鐓㈤梺鏂ユ櫅閸燁垳绮婚幒妤佺厵缂備焦锚婵啰绱掗崼鏇熸锭闂佺鏈銊╁春濡も偓鑿愰柛銉到婢ф彃霉閻撳孩鍤囬柡浣哥Т閻ｆ繈宕橀幆褎娅楃紓鍌氬€搁崰姘跺闯閿濆洤鍨濋柟宄邦儔婵″爼宕ㄩ鍕?
        if not exc:
            exc = (None, None, None)
        # 闂傚倷绀佹禍楣冩⒑閸涘﹤鐏ラ柟纰卞亰瀹曠敻鏌嗗鍛€梺缁橆殔閻擃剚鎷呭宀€鐤€闁圭偓娼欓顖炴⒑閸涘﹤绗掓俊顐ｎ殙閵囨劙宕掑В鑲╁枛閸ㄦ儳鐣烽崶鈺婃敤闂備焦瀵х粙鎴︽偋閸℃鍤曢柟?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤?
        self._function_mode.__exit__(*exc)
        self._dispatch_mode.__exit__(*exc)
        # 闂備礁鎼粔鏉懨洪埡鍜佹晩闁搞儺鍓氶崑婵囥亜閺嶃劌鍤柡鍡樻煥閳藉骞樼憴鍕典哗濡炪倐鏅粻鎾诲箖娴犲惟鐟滃秶鐟ч梻?
        self.enabled = False

    # 濠电偞鍨堕幑浣割浖閵娧嗗С闁跨喓濮寸粈鍌炴煟閹惧啿鐦ㄩ柛鐔锋喘閺岀喎顓奸崶鈺婃Х濠电儑绲藉ú锔炬崲閸曨垰姹查柍褜鍓熼弻锟犲礃閸曨偅鍣洪柣锝変憾閺岋繝宕掑┑鍫熷厹闁割偅娲栫憴锔锯偓骞垮劚濞?
    enable_torch_modes = enable_mindspore_handlers
    disable_torch_modes = disable_mindspore_handlers

    def __enter__(self):
        self.enable_torch_modes()
        # 闂備浇顫夋禍浠嬪礉瀹€鍕煑闁告繃娼綯orch闂備礁鎲＄敮鎺懳涘Δ鍕╀汗闁稿本顕遍悢鐓庣伋鐎规洖娲ㄩ、?
        self._dispatch_mode.__enter__()
        return self

    def __exit__(self, *exc):
        """
        濠电偞鍨堕幐鎼佹晝閿濆洨绠旈柛娑欐綑濡﹢鏌涢妷銏℃珦闁告埃鍋撻梻浣藉吹閸嬫稑螞濡も偓閳诲秹骞掑Δ浣稿壄闂佸憡娲栨禍楣冩煃瑜嶇粈鍕煟閹寸倖鎴︽偂濞嗘劗绠?

        缂傚倷绀侀崐鐑芥嚄閸洖鏋亂Torch婵犵妾ч崑鎾崇暦閸モ晩鏀ㄩ梻浣瑰缁嬫垿寮甸鍌滃崥濠电姵纰嶉崑鐘绘煕閳╁啯鐨戦柕鍫亝缁绘繆顦抽柛鏃€鍨块崺鈧?

        Args:
            *exc: 闁诲酣娼ч埀顒佹倐閹儵鎳滈悽纰樻敵闂佹枼鏅涢崯鈺冩閺嶎厽鐓ユ繛鎴烆焽婢с垽鎮跺顒€鐎柣搴祷閸斿宕戦幘瀛樺缂侇垱娲栨禍鍓х磼濡ゅ嫨鈧偓闁稿鎸婚幏鍛村川婵犲嫷妲繝鐢靛鐏炵晫浼堢紓?
        """
        # 闂傚倷绀佹禍楣冩⒑閸涘﹤鐏╅柣锔剧焵Torch闂備礁鎲＄敮鎺懳涘Δ鍕╀汗闁稿本顕遍悢鐓庣伋鐎规洖娲ㄩ、?
        self._dispatch_mode.__exit__(*exc)
        self.disable_torch_modes(*exc)

    def _move_one_value(self, val):
        """
        闂佽绻愮换鎰涘Δ鈧悾鐑芥偄閸濄儮鏋栧銈呯箰鐎氀囧磻閹剧粯鍤冮柍璇″厴閺呯姴鐣峰┑瀣╅柕澶堝劤閸樻墷indSpore闂備胶绮划鐘诲垂娴兼番鈧?

        Args:
            val: 闂佽崵鍠愬ú鎴︽嚄閺堢數鏄傞梻浣告啞閺岋綁宕濇惔鈾€鏋旈柟杈剧畱绾惧湱鐥銏╂缂佲偓閸曨垱鐓曟繛鍡樏悘鐔访瑰鍕诞鐎殿喕鍗抽、娑樏归妶鍕獢鐎规洜顭堥—鍐焊閺嵮傚婵炶揪绲介幗婊堟倷婵犲洦鈷戦柟缁樺笧缁犳煡鏌涢妸锝呭鐎规洘顨婂鐢告偨閻㈠憡鎯冪紓鍌欑窔閹鎮滈懞銉︽珫?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳绘梻绱掗妸銉︽篂rch4ms闂備胶绮划鐘诲垂娴兼番鈧倿濡搁埡鍌氬壄闂佸憡娲栨禍?
        """
        # 濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崟顓犵劸闂佺粯鍔楅弫鎼佹儉閸涱垳纾介柛鎰ㄦ櫅閻忊晝绱掗鎸庣【閾伙綁鏌嶉妷銊︾彧闁?
        # MindSpore闂備焦鐪归崝宀勫吹濞撴獓ule濠电姰鍨煎▔娑氣偓姘煎櫍楠炲啯绻濋崶銊у姷闂佸搫瀚换鎺旀暜閸℃稒鈷掗柛銉到娴滈箖鏌ｉ悢鍛婄；缂佲偓娴ｅ摜鏆﹂柣鏂垮悑閸嬫垶銇勯幒鍡椾壕闂佹眹鍊曠€氫即骞?
        # 闂佸搫顦弲婊堟偡閳哄懎闂柣鎴ｆ閻銇勮箛鎾村櫤缁楁垹绱撴担鍝勑涢柛瀣崌閺屾稑螖娴ｅ湱顦┑鐐茬墛閸ㄥ灝鐣烽敓鐘冲亹閺夊牃鏅濆瓭缂?
        # if hasattr(val, 'to'):
        #   with self:
        #     return val.to("mindspore")

        # 闁诲氦顫夐悺鏇犱焊濞嗘垵鍨濋柨鐔哄Т閸欏﹪鏌ｉ妷褜娼ch4ms闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柡浣哥Т閻ｆ繈鍩€椤掆偓鐓ら柛褎顨呯粻鎶芥煏婢跺牆濡跨紒鐘崇叀閺?
        if isinstance(val, Tensor):
            return val

        # MindSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸濠电偞鍨堕幐楣冩儍閻氱ch4ms闁诲酣娼ч埢鍫ユ煕?
        from mindspore import Tensor as MSTensor
        if isinstance(val, MSTensor):
            return Tensor(val, self)

        # 闂傚倸鍊搁悧蹇涘磻濞戞碍顫曢柛顐ｆ礃閻撳倿鐓崶銊﹀皑闁稿鎹囧鑽も偓闈涙憸閹插綊鏌℃径鍡樻珕缂佸鐗犻妴渚€骞嬮悙鏉戭潯濡炪倖甯婄粈浣规償?
        return val

    def to_xla(self, values):
        """
        闂佽绻愮换鎰涘Δ鍛劦闁告艾顑夐幃銉╂嚑椤掑倻锛滈梺瑙勫劤椤曨參鍩€椤掍礁顫″銈嗗笂缁€浣规償婵犲倵妲堥柟鎯у濮ｅ攷rch4ms闂備胶绮划鐘诲垂娴兼番鈧倿濡搁敂閿灃濡炪倖鎸炬慨鐢告偩闁秵鐓?

        婵犵數鍋涢ˇ顓㈠礉瀹ュ绀堝ù鐓庣摠閺咁剚鎱ㄥΟ铏癸紞缂佺姴缍婂娲箵閹烘挻鎷遍梺杞扮缁犳澘鈽夐幘鑸垫毆ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濈€规洦浜炴禒锕傛寠婢跺﹦缈诲┑鐐差嚟婵敻鎮у鍛仏鐎规洖婀遍埀顒婄悼閺嗙娀鏌℃径灞藉壉闁告挻鑹鹃悾?

        Args:
            values: 闂備礁鎲￠悧鏇㈠箠鎼淬劌绠氶柛顐犲劚鐟欙箓鏌涢弴鐔虹▓闂備胶顭堥敃銊╁磻閹邦兘鏋旈柟杈剧畱閸愨偓闂佺懓顕慨宄扳枖閵忋倖鐓?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙綁浜堕弻鈥愁吋閸℃浠肩紓渚囧枔閸旀垵顕ｉ幖浣哥闁告挷鑳堕ˇ顕€姊虹粙璺ㄧ婵犫偓瑜版帗鍤堥柟杈劉ndSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸濠电偞鍨堕幐楣冩儍閻氱ch4ms.Tensor
        """

        # 缂傚倷鑳舵慨顓㈠磻閹剧粯鐓曟俊銈勭劍缁€鍫熺箾閸喎鐏撮柡灞芥嚇楠炴帡骞嬮悩鏁屻劑姊洪崫鍕伀濠殿喗鎸抽幆鍐偐绾版ê浜鹃柛锔诲幖娴犙勵殽閻愬弶鍠橀柡浣哥Ф娴狅箓鎮欓鍌ゆ捶濠电偛顕刊顓㈠蓟椤＄ch_pytree
        def tree_map(obj, map_fn):
            if isinstance(obj, (list, tuple)):
                return type(obj)(tree_map(item, map_fn) for item in obj)
            elif isinstance(obj, dict):
                return {k: tree_map(v, map_fn) for k, v in obj.items()}
            return map_fn(obj)

        # 濠电偠鎻紞鈧繛澶嬫礋瀵幎ee_map闂傚倷绀佺粭鎺旂磽瀹ュ拑韬€规洜鍏橀獮蹇曚沪閸撗佸仏闂備胶鎳撶粻宥夊垂濞差亝鍋夐柤纰卞墰绾惧ジ鏌熼幆褜鍤熼柍褜鍓涢埢鏃€銇勯幘璺盒ｉ柣锝堥哺閹便劑鏁愰崨顖滎吅闂備礁寮剁划鎾崇暦?
        res = tree_map(values, self._move_one_value)
        return res

    def t2ms_iso(self, tensors):
        """闂佽绻愮换鎰板极閸炲窎ch4ms Tensor闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柛娆忣槺閳绘梻绱掗埄鍐炬毐ndSpore闁诲酣娼ч埢鍫ユ煕?

        婵犳鍠楃缓鍧楀磹閺囥垹鍚归梺顒€绉撮弸浣肝涙０浣藉厡闁荤喐绻傞湁闁稿繗澹堟竟妯汇亜閿旂晫鍙€鐎规洘宀搁幊婊堝垂椤愶綆鍟€闂備胶顢婇鏍闯椤栨粍顫曟繝闈涱儏閻銇勮箛鎾村櫤缁楁垹绱撴担鍝勑涢柛瀣崌閺屾稑螖娴ｅ湱顦ュ┑鐘亾閻庨潧鎲￠崰鍡涙煥濠靛棙鍣归柣锕€鐖奸弻娑㈠箛椤掍礁娈楅梺绋垮閹告娊骞嗛崘顔肩闁绘凹婀竏Spore闁诲酣娼ч埢鍫ユ煕?
        婵犵數鍋涢ˇ顓㈠礉瀹ュ绀堝ù鐓庣摠閺咁剚鎱ㄥ┑鎾额啂o闂?isomorphic"闂備焦瀵х粙鎴︽偋閸℃稑绠栭柟鎹愵嚙閸戠娀鏌涢弴鐐差暢缂佲偓閸℃稒鐓熼柕濞垮劚椤忣偆绱撻崒姘兼█鐎?

        Args:
            tensors: 闂佽崵鍠愬ú鎴澝归崶顬″綊宕卞☉妯碱唹闂侀潧绻堥崹娲偩鏉堚斁鍋撻棃娑掓瀰闂侀潻绲惧浠嬬嵁鐎ｎ喖鍐€鐟滃秹鎯侀崼鏇熺厱婵鍘ф禍婊呯磼閸楃偟鍩ｉ柡灞界焷缁犳盯寮撮悢鐑樻闂備礁鎼粔鐢稿垂閸︻厼鍨濋柕濞炬櫅閸?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙絿娲漣ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濇鐐差儔瀵€燁槻闁伙箑鐖奸弻娑橆潩閸楃偤鎷籭ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?
        """

        def to_mindspore(x):
            if isinstance(x, Tensor):
                return x.mindspore()
            if isinstance(x, View):
                return x.ms()
            # 濠电姷顣介埀顒€鍟块埀顒€缍婇幃妯诲緞閹邦剙寮峰銈嗙墬缁嬫帡鎮甸鈧绨卹ch.Tensor闂備焦瀵х粙鎴︽嚐椤栫倛鍥煛閸涱喖浠╅梺绯曞墲椤洭宕规總鍛娾拺闁圭粯甯炵粻鎵磼閸楃偟鍩ｉ柡灞界焷缁犳盯寮撮悢鐑樻闂備胶绮〃澶愭煟閿濆倹娅婃鐐叉瀹曘劑寮?
            if isinstance(x, torch.Tensor):
                # Keep tensor semantics for scalar-shaped tensors as well.
                # Auto-converting scalar tensors to Python scalars (via item())
                # can silently turn model buffers (e.g. num_batches_tracked)
                # into ints and break state_dict/EMA logic.
                return self.t2ms_copy(x)
            # 闂備胶顭堢换鎴濓耿閸︻厼鍨濇鐐叉瀹曘劑寮稿畝鍕厵闁煎摜鏁搁埥澶愭煕閵堝纾兼慨妯哄船閻?
            raise TypeError(
                f"Expect a Tensor, View, or torch.Tensor but got {type(x)}; usually this means there is a mixed math between MindSporeTensor and other tensor types"
            )

        # 濠电偠鎻紞鈧繛澶嬫礋瀵?torch_pytree 闂佸搫顦弲婊呯矙閺嶎厹鈧線骞嬮敂鐣屽姷闂佸湱鍎ら崹鍦矓濞差亝鐓涢柛鏇ㄥ幖瀛濋梺姹囧妿婵炩偓闁轰礁绉瑰畷鐓庘攽閸℃﹩妫熼梻?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤?
        import torch.utils._pytree as torch_pytree
        return torch_pytree.tree_map_only(torch.Tensor, to_mindspore, tensors)

    def v2t_iso(self, views):

        def to_tensor(x):
            if isinstance(x, View):
                return x.torch()
            return x

        res = torch_pytree.tree_map_only(View, to_tensor, views)
        return res

    def ms2t_iso(self, ms_values):
        """闂佽绻愮换鎰板箹閻㈢dSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸濠电偞鍨堕幐楣冩儍閻氱ch4ms Tensor

        婵犳鍠楃缓鍧楀磹閺囥垹鍚归梺顒€绉撮弸浣肝涙０浣藉厡闁荤喐绻傞湁闁稿繗澹堟竟妯汇亜閿旂晫鍙€鐎规洘宀搁幊婊堝垂椤愶綆鍟€闂備胶顢婇鏍闯椤栨粍顫曟繝闈涱儏閻銇勮箛鎾村櫤缁楁垿姊洪悜鈺傚櫚闁哄棛鍔噐ch4ms Tensor闂備礁鎲￠悧鏇㈠箠閹惧嚢澶嬬附濡惧dSpore闁诲酣娼ч埢鍫ユ煕?
        婵犵數鍋涢ˇ顓㈠礉瀹ュ绀堝ù鐓庣摠閺咁剚鎱ㄥ┑鎾额啂o闂?isomorphic"闂備焦瀵х粙鎴︽偋閸℃稑绠栭柟鎹愵嚙閸戠娀鏌涢弴鐐差暢缂佲偓閸℃稒鐓熼柕濞垮劚椤忣偆绱撻崒姘兼█鐎?

        Args:
            ms_values: 闂佽崵鍠愬ú鎴澝归崶顬″綊宕卞☉妯碱唹闂侀潧绻堥崹娲偩閻╊摨ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濇鐐差儔瀵€燁槻闁伙箑鐖奸弻娑橆潩閸楃偤鎷籭ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?

        Returns:
            闂佸搫顦遍崕鎰板礈濮橆剛鏆﹂柡灞诲劚鐟欙箓骞栨潏鍓хɑ闁伙絿婀渙rch4ms.Tensor闂備胶鎳撻悺銊╂偋閺囩姭鍋撻崹顐€跨€规洏鍎甸幃宕囩驳缁卞儯h4ms.Tensor闂備焦鐪归崝宀€鈧凹鍙冮幃銉╂嚑椤掑倻锛滈梺瑙勫劤椤曨參鍩€?
        """

        # 濠电偠鎻紞鈧繛澶嬫礋瀵?torch_pytree 闂佸搫顦弲婊呯矙閺嶎厹鈧線骞嬮敂鐣屽姷闂佸湱鍎ら崹鍦矓濞差亝鐓涢柛鏇ㄥ幖瀛濋梺姹囧妿婵炩偓闁轰礁绉瑰畷鐓庘攽閸℃﹩妫熼梻?torchax 闂備焦鐪归崝宀€鈧凹鍓熼幃鍧楀礋椤栨稑浠㈤柣銏╁灣椤?
        import torch.utils._pytree as torch_pytree
        from mindspore import Tensor as MSTensor
        
        def to_torch4ms(x):
            if isinstance(x, MSTensor):
                return Tensor(x, self)
            return x

        return torch_pytree.tree_map_only(MSTensor, to_torch4ms, ms_values)

    def ms2t_copy(self, args):
        """闂佽绻愮换鎰板箹閻㈢dSpore闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸濠电偞鍨堕幐楣冩儊閺堢嚡濠电偞鍨堕幐鎼佹晝閿曗偓閳绘捇骞堥悗顧歰rch闁诲酣娼ч埢鍫ユ煕?

        婵犳鍠楃缓鍧楀磹閺嶎厼绠归梺鍨儐婵瓨绻濇繝鍌氭殭閻犱焦鐓￠弻銈団偓鍦Т琚氱紓浣割槸缂嶅﹤鐣烽敐鍡欑瘈闁告劏鏅滈宥夋⒑绾拋鍤冮柛鐘崇墵钘濋柡灞诲劚缁€鍡涙偣娴ｅ憡璐＄紒鈧崟顖涚厱婵炲棙鍔楁晶顏堟煕閻樺弶鍣虹紒鍌氱У閹棃濮€閳辨帪绠撻弻娑橆潩閸撗呮殸闂佽鍨伴柊锝夊箖娴犲鐏抽柡鍕殼ack闂?

        Args:
            args: 闂備礁鎲￠悧鏇㈠箠鎼淬劌绠氶柛锔绘懆ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?

        Returns:
            闂備礁鎲￠悧鏇㈠箠鎼淬劌绠氶柛锔绘Torch闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?
        """
        from mindspore import Tensor as MSTensor
        return torch_pytree.tree_map_only(
            MSTensor,
            lambda x: mappings.ms2t(x, self.config.use_dlpack_for_data_conversion),
            args)

    def t2ms_copy(self, args):
        """闂佽绻愮换鎰板箰缁€鐑惧┑鐐村灦閹告悂鏁冮敃鈧埢鎾诲箞閻庮櫄orch闁诲酣娼ч埢鍫ユ煕閿濆洤鍔嬫繛纰变邯椤㈡鎷呯粙璺ㄥ搸濠电偞鍨堕幐楣冩儊閻dSpore闁诲酣娼ч埢鍫ユ煕?

        婵犳鍠楃缓鍧楀磹閺嶎厼绠归梺鍨儐婵瓨绻濇繝鍌氭殭閻犱焦鐓￠弻銈団偓鍦Т琚氱紓浣割槸缂嶅﹤鐣烽敐鍡欑瘈闁告劏鏅滈宥夋⒑绾拋鍤冮柛鐘崇墵钘濋柡灞诲劚缁€鍡涙偣娴ｅ憡璐＄紒鈧崟顖涚厱婵炲棙鍔楁晶顏堟煕閻樺弶鍣虹紒鍌氱У閹棃濮€閳辨帪绠撻弻娑橆潩閸撗呮殸闂佽鍨伴柊锝夊箖娴犲鐏抽柡鍕殼ack闂?

        Args:
            args: 闂備礁鎲￠悧鏇㈠箠鎼淬劌绠氶柛锔绘Torch闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?

        Returns:
            闂備礁鎲￠悧鏇㈠箠鎼淬劌绠氶柛锔绘懆ndSpore闁诲酣娼ч埢鍫ユ煕閿濆棙銇濋柟顖氬暣瀹曠喖宕洪幇顔剧＝濞达綀顫夌亸浼存煟?
        """
        return torch_pytree.tree_map_only(
            torch.Tensor,
            lambda x: mappings.t2ms(x, self.config.use_dlpack_for_data_conversion),
            args)

    def override_op_definition(self, op_to_override, op_impl):
        """
        闂佽崵鍠愬ú鏍涘☉妯忕儤绻濋崶褏顔撻悗骞垮劚鐎氼喚绮欐繝鍥ㄧ厽闁靛鍎遍鈺呮煟閿濆洤浜剧紒?

        闂備胶顭堢换瀣归崶顒夋晩闊洦绋掗崑銊╂煏婵犲繒鐣遍柣鎾存礋閺岋繝宕堕妸銉殝閻庤娲樿ぐ鍐煕濞嗗浚妲归柡鍡楃墦閺屾盯骞囬鍌滀紘濠电偛鐗婇崹鍧楃嵁濞嗗浚鍚嬮柛鏇ㄥ幘閳绘洟鏌ｆ惔鈩冭础闁稿鍠栭悰顕€宕堕浣规珫閻庡厜鍋撻柍褜鍓熷顐﹀Χ閸℃瑯娲搁柟鍏肩暘閸婃洖鈻撴导瀛樺€甸悷娆忓閻擃垳绱掗悩闈涙灁缂侇喛顕ц灃闁逞屽墴閹搫鈻庨幇顓烆潯濡炪倖甯婄粈浣规償婵犲洦鈷戞俊鍙夊笧濞嗐垺淇?

        Args:
            op_to_override: 闂佽崵鍠愬ú鎴澝归崶顑锯偓鍛村箚閸曨垰鍐€闁伙綁浜堕弻鐔煎垂椤旀嫎锛勭磽?
            op_impl: 闂備礁鎼崐瑙勭珶閸℃せ鏋旈柟杈剧畱缁犺偐鈧箍鍎辩€氼喚绮欐繝鍥ㄥ€甸柛锔诲幖娴犙勵殽閻愬弶鍠樼€规洘鐟╅幊鐐哄Ψ閿旂瓔鍟€
        """
        # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙濡﹢鏌熼悽鍨闂備胶鎳撻悘婵堢矓瀹曞洨绀婇柡鍐ㄥ€甸崑鎾绘偨閻㈠憡瀵橀柛鏇ㄥ灣瀹撲線鏌ょ粙璺ㄤ粵闁哄棗鐗撻弻?
        self._ops[op_to_override] = ops_registry.Operator(
            op_to_override,
            op_impl,
            is_mindspore_function=False,
            is_user_defined=True,
            needs_env=False,
            is_view_op=False
        )

    @contextlib.contextmanager
    def override_property(self, **kwargs):
        """
        濠电偞鍨堕幐鎼佹偤閵娿儺娓婚柛灞剧矋閸熸椽鏌涢埄鍐噭缁惧彞鍗冲鍫曞煛閸屾艾顫戝銈冨灪閸ㄥ灝顕ｉ鐐磯闁惧繗顫夐崜鎴︽⒑閻熺増鍣洪柣锝呭船閳藉骞樼粵瑙勵暭缂備焦顨呴幊妯侯嚕椤掑嫬鐐婇柍鍝勶工閹線姊洪懡銈呬粶婵☆偅顨呴埢?

        闂備胶顭堢换瀣归崶顒夋晩闊洦绋掗崑銊╂煏婵犲繒鐣遍柣鎾存礋閺屾盯鏁傞崫鍕瀷婵犮垼顫夌敮鐐哄焵椤掑喚娼愰柣顓у枤缁參宕掑☉姘ｆ灃闁诲函绲块埀顒夊枛閳藉骞欓崘銊ョ婵犮垼娉涚粔鐟邦嚕椤曗偓瀵敻宕归銏犱紟闂備浇銆€閸嬫捇鏌涢敂鍓ф毎濠电姭鎷冮崘銊︽濠电偛鐗婇崹璺侯焽婵犳艾绠涢柡鈧禒瀣厸闁告劦鍘界涵楣冩煟椤愶綇鑰挎鐐╁亾閻熸粍绻勫Σ鎰攽閸ワ妇绠氭繛锝呮川椤檻h闂備線娼уΛ鏃堝垂椤ｆΕg缂傚倷鐒︾粙鎴︽煃?
        濠电偞鍨堕幐鎼佹晝閿濆洨绠旈柛娑欐綑濡﹢鏌涢妷銏℃珖婵炲鍨介弻鈩冨緞鐏炶姤鐎婚梺璇″枟椤ㄥ﹪寮鍥︽勃闁伙絽鏈崜鎴︽⒑閻熸澘鏆熸繛鍫熸そ閺岀喖宕硅ぐ鎹ゅ洭寮婚妷銉ь槴婵☆偊顣﹂懗鍫曟⒑閸涘﹥灏紒澶庢硾閳绘捇骞嬮敃鈧壕鍦磼濡ゅ嫨鈧偓闁?

        Args:
            **kwargs: 闂佽崵鍠愬ú鎴澝归崶顑锯偓鍛村箚閸曨垰鍐€闁伙綁浜堕幃姗€鎮欓棃娑楁勃闂侀€炲啫鏆欓柟鎼炲€濋弻娑滅疀濮橆剛鍘梺鍝勮嫰閿曨亜鐣?
        """
        # 闂備礁鎲＄敮妤冪矙閹寸姷纾介柟鎹愵嚙濡﹢鏌熼悽鍨闂佽绻掗崑鐔煎磻閻愬搫鐒甸柛鎰劤濞堟悂鏌ｉ悩闈涗汗闁逞屽墮閻ゅ洨鈧碍鐟╅幃妯跨疀閹炬惌妫￠梺鍝勮嫰閿曪附绂掗敃鍌涘€风紒顔炬嚀娴滃墽鎲告惔銊ラ敜濠电姴娲ょ粈澶愭煟濡绲婚柣鎾冲€块幃姗€鎮欓棃娑楁勃闂侀€炲啫顏柛銊ㄦ閳?
        new_prop = self.param.override(**kwargs)
        self._property.content.append(new_prop)
        yield
        self._property.content.pop()
